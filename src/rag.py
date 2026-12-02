"""Part D task 4: chunking, retrieval, grounded answers and evaluation."""
import os
import re
from functools import lru_cache

import chromadb
import pandas as pd
from chromadb.utils import embedding_functions

from llm_client import ROOT, call_llm  # first: puts the repo root on sys.path
import mock_llm
from readme_tools import update_readme

POLICY_DIR = ROOT / "data" / "policies"
FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = (
    "POLICY ASSISTANT. Answer using only the context below. "
    "If the context does not contain the answer, say you do not have enough information."
)
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."
# Set EMBEDDING=onnx only if PyTorch cannot be installed (allowed by the brief).
USE_ONNX = os.getenv("EMBEDDING", "").lower() == "onnx"


def chunk_text(text, size=400, overlap=60):
    """Character chunks starting every (size - overlap) characters."""
    return [text[start:start + size]
            for start in range(0, max(len(text) - overlap, 0), size - overlap)]


@lru_cache(maxsize=None)
def embedding_function():
    """all-MiniLM-L6-v2, loaded once."""
    if USE_ONNX:
        return embedding_functions.ONNXMiniLM_L6_V2()
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


@lru_cache(maxsize=None)
def build_collection(size=400, overlap=60):
    """In-memory cosine collection of all policy chunks for one chunk size."""
    client = chromadb.Client()
    collection = client.get_or_create_collection(
        name=f"policies_{size}_{overlap}",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function(),
    )
    ids, documents, metadatas = [], [], []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        for number, chunk in enumerate(chunk_text(path.read_text(encoding="utf-8"), size, overlap)):
            ids.append(f"{path.stem}-{number}")
            documents.append(chunk)
            metadatas.append({"source": path.name, "chunk": number})
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return collection


def retrieve(query, k=3, size=400, overlap=60):
    """Top-k chunks as dicts with source, similarity (1 - distance) and text."""
    result = build_collection(size, overlap).query(query_texts=[query], n_results=k)
    return [
        {"source": meta["source"], "similarity": 1 - distance, "text": text}
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0])
    ]


def format_context(hits):
    """Each chunk under its [file name], separated by blank lines."""
    return "\n\n".join(f"[{hit['source']}]\n{hit['text']}" for hit in hits)


def load_questions():
    """The 16 supplied evaluation questions."""
    return pd.read_csv(ROOT / "data" / "raw" / "policy_eval.csv").fillna("")


@lru_cache(maxsize=None)
def similarity_bounds():
    """(lowest answerable, highest unanswerable) top-1 similarity at 400/60."""
    answerable, unanswerable = [], []
    for row in load_questions().itertuples():
        group = answerable if row.expected_file else unanswerable
        group.append(retrieve(row.question, k=1)[0]["similarity"])
    return min(answerable), max(unanswerable)


def threshold():
    """Midpoint between the two similarity ranges."""
    return sum(similarity_bounds()) / 2


def answer(question, size=400, overlap=60):
    """Return (answer, sources); below the threshold the model is not called."""
    hits = retrieve(question, 3, size, overlap)
    sources = [hit["source"] for hit in hits]
    if hits[0]["similarity"] < threshold():
        return FALLBACK, sources
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    reply = call_llm([
        {"role": "system", "content": GROUNDED_SYSTEM},
        {"role": "user", "content": user},
    ])
    return reply, sources


def contains(text, fact):
    """Case-insensitive containment, ignoring line breaks and extra spaces."""
    return " ".join(fact.lower().split()) in " ".join(text.lower().split())


def keyword_baseline(questions):
    """Number of answerable questions whose most-shared-words file is correct."""
    def words(text):
        return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP

    files = {p.name: words(p.read_text(encoding="utf-8")) for p in sorted(POLICY_DIR.glob("*.txt"))}
    correct = 0
    for row in questions[questions["expected_file"] != ""].itertuples():
        # max() keeps the first (alphabetically earliest) file on ties
        best = max(files, key=lambda name: len(files[name] & words(row.question)))
        correct += best == row.expected_file
    return correct


def chunk_experiment(questions, size, overlap):
    """(chunk count, facts found in top 3, grounded answers containing the fact)."""
    in_chunks = in_answers = 0
    for row in questions[questions["expected_file"] != ""].itertuples():
        hits = retrieve(row.question, 3, size, overlap)
        in_chunks += any(contains(hit["text"], row.expected_fact) for hit in hits)
        in_answers += contains(answer(row.question, size, overlap)[0], row.expected_fact)
    return build_collection(size, overlap).count(), in_chunks, in_answers


def main():
    """Evaluate at 400/60 and 200/30, save rag_eval.csv and update README."""
    questions = load_questions()
    mock_llm.reset()
    rows = []
    for row in questions.itertuples():
        hits = retrieve(row.question)
        grounded, _ = answer(row.question)
        ungrounded = call_llm([
            {"role": "system", "content": UNGROUNDED_SYSTEM},
            {"role": "user", "content": row.question},
        ])
        rows.append({
            "question": row.question,
            "expected_file": row.expected_file,
            "top1_source": hits[0]["source"],
            "top1_similarity": round(hits[0]["similarity"], 4),
            "hit_at_3": row.expected_file in [h["source"] for h in hits],
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded,
        })
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "outputs" / "rag_eval.csv", index=False)

    known = table["expected_file"] != ""
    answerable, unanswerable = table[known], table[~known]
    facts = sum(contains(a, f) for a, f in zip(answerable["grounded_answer"],
                                               questions[known]["expected_fact"]))
    low, high = similarity_bounds()
    closest = unanswerable.loc[unanswerable["top1_similarity"].idxmax()]
    big = chunk_experiment(questions, 400, 60)
    small = chunk_experiment(questions, 200, 30)
    scores_a, scores_u = answerable["top1_similarity"], unanswerable["top1_similarity"]
    name = "ONNXMiniLM_L6_V2" if USE_ONNX else "SentenceTransformerEmbeddingFunction (all-MiniLM-L6-v2)"
    if low > high:
        margin_note = (f"The two ranges do not overlap. The threshold has only {(low - high) / 2:.3f} "
                       "of margin on each side, so a different embedding build could flip a borderline question.")
    else:
        margin_note = (f"**The two ranges overlap by {high - low:.3f}, so no threshold separates them "
                       "perfectly; check which questions are misclassified.**")
    report = f"""| Measure | Result |
|---|---|
| Embedding function | {name} |
| Chunks at 400/60 | {big[0]} |
| Correct file in top 3 | {int(answerable['hit_at_3'].sum())} of 12 |
| Correct file at top 1 | {int((answerable['top1_source'] == answerable['expected_file']).sum())} of 12 |
| Answerable top-1 similarity | {scores_a.min():.3f} to {scores_a.max():.3f} (mean {scores_a.mean():.3f}) |
| Unanswerable top-1 similarities | {', '.join(f'{s:.3f}' for s in scores_u)} |
| Keyword baseline, top-1 correct | {keyword_baseline(questions)} of 12 |
| Rejection threshold | {threshold():.3f} |
| Window between the ranges | {low - high:.3f} |
| Grounded answers containing the fact | {facts} of 12 |
| Unanswerable questions given the fallback | {int((unanswerable['grounded_answer'] == FALLBACK).sum())} of 4 |
| Distinct ungrounded answers over 16 questions | {table['ungrounded_answer'].nunique()} |

{margin_note}

The unanswerable question closest to being accepted was "{closest['question']}" (similarity {closest['top1_similarity']:.3f}, nearest file {closest['top1_source']}).

| Chunk size / overlap | Chunks | Fact in top-3 chunks | Grounded answers with the fact |
|---|---:|---:|---:|
| 400 / 60 | {big[0]} | {big[1]} of 12 | {big[2]} of 12 |
| 200 / 30 | {small[0]} | {small[1]} of 12 | {small[2]} of 12 |"""
    update_readme("RAG", report)
    print(report)


if __name__ == "__main__":
    main()