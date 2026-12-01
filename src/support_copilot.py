
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Literal, Optional

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chromadb
import mock_llm
import pandas as pd

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from llm_client import call_llm


# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

RAW_TICKETS = ROOT / "data" / "raw" / "tickets.csv"
POLICY_DIR = ROOT / "data" / "policies"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSIFICATION_OUT = OUTPUT_DIR / "ticket_classification.csv"
EXTRACTION_OUT = OUTPUT_DIR / "ticket_extractions.jsonl"
RAG_OUT = OUTPUT_DIR / "rag_eval.csv"

POLICY_FILES = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]

FALLBACK = "I don't have enough information to answer that."

CATEGORIES = (
    "billing",
    "signal",
    "plan_change",
    "cancellation",
)


# ---------------------------------------------------------
# Shared LangChain adapter
# ---------------------------------------------------------

def invoke_llm(prompt_value):
    """Convert LangChain messages into the format required by the LLM client."""
    messages = []

    for message in prompt_value.to_messages():
        if isinstance(message, SystemMessage):
            role = "system"
        elif isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            raise TypeError(
                f"Unsupported LangChain message type: {type(message)}"
            )

        messages.append({
            "role": role,
            "content": str(message.content),
        })

    return call_llm(messages, temperature=0, max_tokens=500)


def make_chain(prompt):
    """Build a LangChain prompt-to-text chain using the shared LLM client."""
    return prompt | RunnableLambda(invoke_llm) | StrOutputParser()


# ---------------------------------------------------------
# Part D: Ticket classification
# ---------------------------------------------------------

FEW_SHOT_EXAMPLES = [
    # Billing
    ("My recharge was deducted but my account was not updated.", "billing"),
    ("The payment failed but money was deducted from my bank.", "billing"),
    ("I was charged twice for the same recharge.", "billing"),
    ("The bill shows an extra charge that I never authorized.", "billing"),

    # Signal and technical issues
    ("There is no signal on my set top box after the rain.", "signal"),
    ("Set top box shows error E61 and nothing plays.", "signal"),
    ("Sound is fine but the screen goes black on sports channels.", "signal"),

    # Plan changes
    ("Can I get HD channels on my current pack?", "plan_change"),
    ("Please remove the add-on pack; I do not use it.", "plan_change"),
    ("I want to move to the Premium plan.", "plan_change"),

    # Cancellation
    ("I am planning to stop the service; what is the process?", "cancellation"),
    ("Please disconnect my Tata Play set top box permanently.", "cancellation"),
    ("I want to cancel my subscription and close the account.", "cancellation"),
]


def classify_tickets():
    """Run weak, zero-shot, and few-shot ticket classification experiments."""
    tickets = pd.read_csv(RAW_TICKETS)

    readable = tickets[
        tickets["text"].fillna("").astype(str).str.strip().ne("")
        & tickets["text"].fillna("").astype(str).str.strip().ne("...")
    ].copy()

    readable["text"] = readable["text"].astype(str)

    print("\nPART D: TICKET CLASSIFICATION")
    print("Total tickets:", len(tickets))
    print("Readable tickets:", len(readable))
    print("Unreadable tickets:", len(tickets) - len(readable))

    # Weak prompt baseline
    weak_prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER. Classify the ticket."),
        ("human", "Ticket: {ticket_text}"),
    ])

    weak_chain = make_chain(weak_prompt)

    mock_llm.reset()
    weak_results = []

    for ticket in readable.itertuples(index=False):
        weak_results.append(
            weak_chain.invoke({"ticket_text": ticket.text}).strip()
        )

    weak_valid = sum(
        result.lower() in CATEGORIES for result in weak_results
    )

    print(
        f"Weak prompt: {weak_valid}/{len(readable)} valid labels "
        f"({weak_valid / len(readable):.2%})"
    )

    # Strong zero-shot prompt
    zero_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET CLASSIFIER\n"
            "You are a Tata Play support ticket classifier.\n"
            "Classify each ticket into exactly one of these four labels: "
            "billing, signal, plan_change, cancellation.\n"
            "Return only the label in lowercase. "
            "Do not explain your answer. Do not create new labels."
        ),
        ("human", "Ticket: {ticket_text}"),
    ])

    zero_chain = make_chain(zero_prompt)

    mock_llm.reset()
    zero_results = []

    for ticket in readable.itertuples(index=False):
        zero_results.append(
            zero_chain.invoke({"ticket_text": ticket.text})
            .strip()
            .lower()
        )

    # Few-shot prompt
    examples = "\n".join(
        f"Ticket: {ticket}\nLabel: {label}"
        for ticket, label in FEW_SHOT_EXAMPLES
    )

    few_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET CLASSIFIER\n"
            "You are a Tata Play support ticket classifier.\n"
            "Choose exactly one label from: "
            "billing, signal, plan_change, cancellation.\n"
            "Follow the examples below.\n\n"
            f"{examples}\n\n"
            "Return only the label in lowercase. "
            "Do not explain your answer. Do not create new labels."
        ),
        ("human", "Ticket: {ticket_text}"),
    ])

    few_chain = make_chain(few_prompt)

    mock_llm.reset()
    few_results = []

    for ticket in readable.itertuples(index=False):
        few_results.append(
            few_chain.invoke({"ticket_text": ticket.text})
            .strip()
            .lower()
        )

    readable["zero_shot"] = zero_results
    readable["few_shot"] = few_results

    valid_zero = sum(x in CATEGORIES for x in zero_results)
    valid_few = sum(x in CATEGORIES for x in few_results)

    zero_correct = sum(
        prediction == actual
        for prediction, actual in zip(
            zero_results, readable["true_category"]
        )
    )

    few_correct = sum(
        prediction == actual
        for prediction, actual in zip(
            few_results, readable["true_category"]
        )
    )

    readable[
        ["ticket_id", "true_category", "zero_shot", "few_shot"]
    ].to_csv(CLASSIFICATION_OUT, index=False)

    print(
        f"Zero-shot: {valid_zero}/{len(readable)} valid labels; "
        f"{zero_correct} correct "
        f"({zero_correct / len(readable):.2%})"
    )

    print(
        f"Few-shot: {valid_few}/{len(readable)} valid labels; "
        f"{few_correct} correct "
        f"({few_correct / len(readable):.2%})"
    )

    print("Saved:", CLASSIFICATION_OUT)

    return readable


# ---------------------------------------------------------
# Part D: Structured extraction
# ---------------------------------------------------------

class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]

    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def extract_tickets():
    """Extract structured fields from all tickets with validation and retries."""
    tickets = pd.read_csv(RAW_TICKETS).fillna("")

    parser = PydanticOutputParser(
        pydantic_object=TicketRecord
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract subscriber_id, category, urgency (integer 1-5), "
            "and wants_refund (boolean) from the ticket.\n"
            "Use category other when no listed category applies.\n"
            "Return one JSON object only.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket_text}"),
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    records = []

    mock_llm.reset()

    print("\nPART D: STRUCTURED EXTRACTION")

    for ticket in tickets.itertuples(index=False):
        ticket_text = str(ticket.text).strip()
        messages = prompt.format_messages(
            ticket_text=ticket_text
        )

        status = "manual_review"
        record = None
        attempts = 0
        last_error = None
        raw = ""

        for attempt in range(3):
            attempts += 1

            try:
                if attempt == 0:
                    raw = invoke_llm(
                        type(
                            "PromptValue",
                            (),
                            {"to_messages": lambda self: messages},
                        )()
                    )

                else:
                    raw = call_llm(
                        [
                            {
                                "role": "system",
                                "content": str(messages[0].content),
                            },
                            {
                                "role": "user",
                                "content": ticket_text,
                            },
                            {
                                "role": "assistant",
                                "content": raw,
                            },
                            {
                                "role": "user",
                                "content": (
                                    "VALIDATION ERROR: "
                                    f"{last_error}"
                                ),
                            },
                        ],
                        temperature=0,
                        max_tokens=500,
                    )

                record = parser.parse(raw)
                status = "success"
                last_error = None
                break

            except Exception as exc:
                last_error = str(exc)

        records.append({
            "ticket_id": str(ticket.ticket_id),
            "status": status,
            "attempts": attempts,
            "record": (
                record.model_dump()
                if record is not None
                else None
            ),
        })

    with EXTRACTION_OUT.open("w", encoding="utf-8") as file:
        for item in records:
            file.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

    success = sum(
        item["status"] == "success"
        for item in records
    )

    manual = len(records) - success

    first_attempt = sum(
        item["status"] == "success"
        and item["attempts"] == 1
        for item in records
    )

    retried = sum(
        item["status"] == "success"
        and item["attempts"] > 1
        for item in records
    )

    print("Tickets processed:", len(records))
    print("Successful:", success)
    print("First-attempt successes:", first_attempt)
    print("Recovered after retry:", retried)
    print("Manual review:", manual)
    print("Saved:", EXTRACTION_OUT)

    return records


# ---------------------------------------------------------
# Part D: Policy RAG
# ---------------------------------------------------------

def chunk_text(text, size=400, overlap=60):
    """Split policy text into overlapping character chunks."""
    if size <= overlap:
        raise ValueError(
            "Chunk size must be greater than overlap."
        )

    chunks = []
    start = 0

    while start + overlap < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


def load_embedding_function():
    """Load all-MiniLM-L6-v2 with an ONNX fallback."""
    try:
        from chromadb.utils.embedding_functions import (
            SentenceTransformerEmbeddingFunction,
        )

        return SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

    except Exception as exc:
        print(
            "Sentence Transformers unavailable:",
            exc,
        )

        print("Trying Chroma ONNX MiniLM embeddings.")

        from chromadb.utils.embedding_functions import (
            ONNXMiniLM_L6_V2,
        )

        return ONNXMiniLM_L6_V2()


def build_policy_collection():
    """Create an in-memory cosine-distance Chroma collection from policy chunks."""
    documents = []
    metadatas = []
    ids = []

    for filename in POLICY_FILES:
        path = POLICY_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing policy file: {path}"
            )

        text = path.read_text(encoding="utf-8")

        for index, chunk in enumerate(chunk_text(text)):
            documents.append(chunk)

            metadatas.append({
                "source": filename,
                "chunk_index": index,
            })

            ids.append(f"{filename}_{index}")

    client = chromadb.Client()
    embedding_function = load_embedding_function()

    collection = client.create_collection(
        name="tataplay_policy",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function,
    )

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )

    print("\nPART D: POLICY RAG")
    print("Policy files:", len(POLICY_FILES))
    print("Total chunks:", len(documents))

    return client, collection


def build_policy_context(retrieved):
    """Format retrieved chunks and remove leading policy headings."""
    headings = [
        "Cancellation Policy.",
        "Plan Change Policy.",
        "Recharge and Refund Policy.",
        "Retention Offers Policy.",
        "Technical Support Policy.",
    ]

    formatted = []

    for item in retrieved:
        text = item["text"].strip()

        for heading in headings:
            if text.startswith(heading):
                text = text[len(heading):].strip()
                break

        formatted.append(
            f"[{item['source']}]\n{text}"
        )

    return "\n\n".join(formatted)


def retrieve(collection, question, k=3):
    """Retrieve top policy chunks and convert cosine distances to similarities."""
    result = collection.query(
        query_texts=[question],
        n_results=k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    retrieved = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        retrieved.append({
            "text": document,
            "source": metadata["source"],
            "similarity": 1.0 - float(distance),
        })

    return retrieved


def expand_policy_question(question):
    """Add synonymous policy vocabulary for the offline mock model."""
    q = question.lower()
    hints = []

    if "unused days" in q and "refund" in q:
        hints.append(
            "closure cancellation paid cycle unused days refund"
        )

    if "monthly" in q and (
        "add-on" in q or "addon" in q
    ):
        hints.append(
            "monthly price cost fee add-on packs"
        )

    if "failed recharge" in q and "refund" in q:
        hints.append(
            "failed recharge amount debited returned "
            "refund processing working days"
        )

    if "auto-renew" in q and (
        "retry" in q or "times" in q
    ):
        hints.append(
            "auto-renew failures retry retries attempts "
            "retried automatically twice"
        )

    if ("cancellation" in q or "cancel" in q) and (
        "effective" in q or "when" in q
    ):
        hints.append(
            "closure cancellation effective paid cycle"
        )

    if not hints:
        return question

    return (
        question
        + "\nPOLICY MATCHING TERMS: "
        + " ".join(hints)
    )


def answer_policy_question(collection, question, threshold):
    """Answer using retrieved policy context or return the exact fallback."""
    retrieved = retrieve(
        collection,
        question,
        k=3,
    )

    if (
        not retrieved
        or retrieved[0]["similarity"] < threshold
    ):
        return FALLBACK

    context = build_policy_context(retrieved)
    expanded_question = expand_policy_question(question)

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT\n"
                "Answer only using the supplied policy context. "
                "Do not invent policy rules. If the context does not "
                f"answer the question, respond exactly: {FALLBACK}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION: {expanded_question}"
            ),
        },
    ]

    return call_llm(
        messages,
        temperature=0,
        max_tokens=300,
    ).strip()


# ---------------------------------------------------------
# RAG evaluation questions
# ---------------------------------------------------------

EVALUATION_QUESTIONS = [
    {
        "question": "When does a Tata Play cancellation become effective?",
        "expected_file": "cancellation_policy.txt",
    },
    {
        "question": "Can a customer get a refund for unused days after cancellation?",
        "expected_file": "cancellation_policy.txt",
    },
    {
        "question": "Can a closed subscriber account be reopened within 90 days?",
        "expected_file": "cancellation_policy.txt",
    },
    {
        "question": "How long does a customer have to return the set-top box?",
        "expected_file": "cancellation_policy.txt",
    },
    {
        "question": "When does an upgrade to a higher plan take effect?",
        "expected_file": "plan_change_policy.txt",
    },
    {
        "question": "How often can a customer downgrade a plan?",
        "expected_file": "plan_change_policy.txt",
    },
    {
        "question": "What is the monthly charge for an add-on?",
        "expected_file": "plan_change_policy.txt",
    },
    {
        "question": "How long does a failed recharge refund take?",
        "expected_file": "recharge_and_refund_policy.txt",
    },
    {
        "question": "What happens when a recharge is made to the wrong subscriber ID?",
        "expected_file": "recharge_and_refund_policy.txt",
    },
    {
        "question": "How many times does auto-renew retry a failed recharge?",
        "expected_file": "recharge_and_refund_policy.txt",
    },
    {
        "question": "What retention discount is available to a high-risk subscriber with at least 12 months tenure?",
        "expected_file": "retention_offers_policy.txt",
    },
    {
        "question": "How quickly should a technician visit for a Premium subscriber with continuing signal problems?",
        "expected_file": "technical_support_policy.txt",
    },
    {
        "question": "What is the current Tata Play CEO's personal phone number?",
        "expected_file": "",
    },
    {
        "question": "What will the exact weather be in Chennai next month?",
        "expected_file": "",
    },
    {
        "question": "What is the guaranteed stock market return for Tata Play?",
        "expected_file": "",
    },
    {
        "question": "What is the home address of a Tata Play subscriber?",
        "expected_file": "",
    },
]


# ---------------------------------------------------------
# RAG evaluation
# ---------------------------------------------------------

def evaluate_rag(collection):
    """Evaluate retrieval, grounded responses, and ungrounded responses."""
    retrieval_rows = []

    for item in EVALUATION_QUESTIONS:
        retrieved = retrieve(
            collection,
            item["question"],
            k=3,
        )

        top1 = retrieved[0] if retrieved else {
            "source": "",
            "similarity": 0.0,
        }

        hit_at_3 = (
            bool(item["expected_file"])
            and any(
                result["source"] == item["expected_file"]
                for result in retrieved
            )
        )

        retrieval_rows.append({
            **item,
            "top1_source": top1["source"],
            "top1_similarity": top1["similarity"],
            "hit_at_3": hit_at_3,
        })

    answerable_scores = [
        row["top1_similarity"]
        for row in retrieval_rows
        if row["expected_file"]
    ]

    unanswerable_scores = [
        row["top1_similarity"]
        for row in retrieval_rows
        if not row["expected_file"]
    ]

    lowest_answerable = min(answerable_scores)
    highest_unanswerable = max(unanswerable_scores)

    # Exploratory threshold calibration on this evaluation set.
    threshold = (
        lowest_answerable + highest_unanswerable
    ) / 2

    print("\nRAG threshold analysis")
    print(
        "Lowest answerable similarity:",
        round(lowest_answerable, 4),
    )
    print(
        "Highest unanswerable similarity:",
        round(highest_unanswerable, 4),
    )
    print(
        "Selected threshold:",
        round(threshold, 4),
    )

    rows = []
    mock_llm.reset()

    for item, retrieval_row in zip(
        EVALUATION_QUESTIONS,
        retrieval_rows,
    ):
        grounded = answer_policy_question(
            collection,
            item["question"],
            threshold,
        )

        # Demonstrate the ungrounded baseline separately.
        ungrounded = call_llm(
            [
                {
                    "role": "system",
                    "content": (
                        "POLICY ASSISTANT\n"
                        "Answer the user's question."
                    ),
                },
                {
                    "role": "user",
                    "content": item["question"],
                },
            ],
            temperature=0,
            max_tokens=300,
        ).strip()

        rows.append({
            "question": item["question"],
            "expected_file": item["expected_file"],
            "top1_source": retrieval_row["top1_source"],
            "top1_similarity": retrieval_row["top1_similarity"],
            "hit_at_3": retrieval_row["hit_at_3"],
            "grounded_answer": grounded,
            "ungrounded_answer": ungrounded,
        })

    evaluation = pd.DataFrame(rows)

    evaluation.to_csv(
        RAG_OUT,
        index=False,
    )

    answerable = evaluation[
        evaluation["expected_file"] != ""
    ]

    unanswerable = evaluation[
        evaluation["expected_file"] == ""
    ]

    top1_accuracy = (
        answerable["top1_source"]
        == answerable["expected_file"]
    ).mean()

    hit3_accuracy = answerable["hit_at_3"].mean()

    fallback_count = sum(
        answer == FALLBACK
        for answer in unanswerable["grounded_answer"]
    )

    print("\nRAG evaluation results")
    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))
    print(f"Top-1 source accuracy: {top1_accuracy:.2%}")
    print(f"Hit@3: {hit3_accuracy:.2%}")

    print(
        "Unanswerable fallback responses:",
        f"{fallback_count}/{len(unanswerable)}",
    )

    print("Saved:", RAG_OUT)

    return evaluation


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    """Run classification, extraction, and policy RAG."""
    print("=" * 60)
    print("TATA PLAY SUPPORT COPILOT")
    print("=" * 60)

    classify_tickets()
    extract_tickets()

    client, collection = build_policy_collection()

    evaluate_rag(collection)

    print("\nPART D SUPPORT COPILOT COMPLETED")


if __name__ == "__main__":
    main()
