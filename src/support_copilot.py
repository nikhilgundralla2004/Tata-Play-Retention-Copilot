
"""
Part D: Tata Play Support Copilot.

Components:
1. Ticket classification: keyword, zero-shot and few-shot
2. Structured ticket extraction using Pydantic
3. Policy RAG using ChromaDB and TF-IDF
4. Policy question-answering evaluation
5. Retention brief generation

Run from repository root:
    python src/support_copilot.py
"""

from pathlib import Path
import json
import re
import sys
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report


# --------------------------------------------------
# 1. PROJECT PATHS AND IMPORTS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_client import chat
import mock_llm

RAW = ROOT / "data" / "raw"
POLICIES = ROOT / "data" / "policies"
OUT = ROOT / "outputs"

OUT.mkdir(parents=True, exist_ok=True)

LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


# --------------------------------------------------
# 2. PYDANTIC EXTRACTION SCHEMA
# --------------------------------------------------

class TicketExtraction(BaseModel):

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def safe_json_loads(raw):
    """Parse JSON safely and reject empty or invalid responses."""

    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("LLM returned an empty response.")

    cleaned = raw.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE
    ).strip()

    return json.loads(cleaned)


def save_json(path, data):
    """Save formatted JSON output."""

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


# --------------------------------------------------
# 4. KEYWORD-BASED TICKET CLASSIFICATION
# --------------------------------------------------

def weak_rule_classifier(ticket):

    text = str(ticket).lower()

    rules = {
        "billing": [
            "charged", "deducted", "payment", "bill",
            "refund", "recharge", "money"
        ],

        "signal": [
            "signal", "picture", "freezing",
            "pixelation", "screen", "channels",
            "set top box"
        ],

        "plan_change": [
            "plan", "upgrade", "pack", "switch",
            "hd channels", "add-on"
        ],

        "cancellation": [
            "cancel", "close", "closing",
            "stop the service", "disconnect"
        ]
    }

    counts = {
        label: sum(term in text for term in terms)
        for label, terms in rules.items()
    }

    return max(
        LABELS,
        key=lambda label: (
            counts[label],
            -LABELS.index(label)
        )
    )


# --------------------------------------------------
# 5. TICKET CLASSIFICATION
# --------------------------------------------------

def classify_tickets(tickets, examples):

    zero_system = (
        "TICKET CLASSIFIER\n"
        "Classify the customer ticket into exactly one of "
        "billing, signal, plan_change, cancellation. "
        "Return only the label."
    )

    example_text = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples.itertuples(index=False)
    )

    few_system = (
        zero_system
        + "\nUse these labelled examples:\n"
        + example_text
    )

    rows = []

    for row in tickets.itertuples(index=False):

        text = str(row.text)

        weak = weak_rule_classifier(text)

        zero = chat(
            [
                {"role": "system", "content": zero_system},
                {"role": "user", "content": text}
            ],
            max_tokens=30
        ).strip().lower()

        few = chat(
            [
                {"role": "system", "content": few_system},
                {"role": "user", "content": text}
            ],
            max_tokens=30
        ).strip().lower()

        if zero not in LABELS:
            zero = "billing"

        if few not in LABELS:
            few = "billing"

        rows.append({
            "ticket_id": row.ticket_id,
            "subscriber_id": row.subscriber_id,
            "text": text,
            "true_category": row.true_category,
            "weak_label": weak,
            "zero_shot_label": zero,
            "few_shot_label": few
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT / "ticket_classification.csv",
        index=False
    )

    metrics = {}

    for column in [
        "weak_label",
        "zero_shot_label",
        "few_shot_label"
    ]:

        metrics[column] = {
            "accuracy": float(
                accuracy_score(
                    result["true_category"],
                    result[column]
                )
            ),

            "report": classification_report(
                result["true_category"],
                result[column],
                output_dict=True,
                zero_division=0
            )
        }

    save_json(
        OUT / "ticket_classification_metrics.json",
        metrics
    )

    print("\nTicket classification completed.")

    for name, value in metrics.items():

        print(
            name,
            round(value["accuracy"], 4)
        )

    return result


# --------------------------------------------------
# 6. STRUCTURED TICKET EXTRACTION
# --------------------------------------------------

def extract_tickets(tickets):

    system = (
        "TICKET EXTRACTOR\n"
        "Extract subscriber_id, category, urgency (integer 1-5), "
        "and wants_refund (boolean). "
        "Return one JSON object only. "
        "category must be billing, signal, plan_change, or cancellation. "
        "Do not include Markdown or explanations. "
        "Use null when subscriber_id is unavailable."
    )

    records = []

    successful_count = 0
    skipped_count = 0
    failed_count = 0

    for row in tickets.itertuples(index=False):

        ticket_text = str(row.text).strip()

        if ticket_text.lower() in ("", "...", "…", "nan"):

            records.append({
                "ticket_id": row.ticket_id,
                "subscriber_id": row.subscriber_id,
                "category": None,
                "urgency": None,
                "wants_refund": None,
                "status": "skipped",
                "skip_reason": "Empty or placeholder ticket text"
            })

            skipped_count += 1
            continue

        original_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": ticket_text}
        ]

        messages = list(original_messages)

        last_error = None
        successful = False

        # Initial attempt + two correction attempts.
        for attempt in range(3):

            raw = chat(
                messages,
                max_tokens=160
            )

            try:

                parsed = safe_json_loads(raw)

                valid = TicketExtraction.model_validate(parsed)

                records.append({
                    "ticket_id": row.ticket_id,
                    "subscriber_id": valid.subscriber_id,
                    "category": valid.category,
                    "urgency": valid.urgency,
                    "wants_refund": valid.wants_refund,
                    "status": "success"
                })

                successful = True
                successful_count += 1
                break

            except (
                json.JSONDecodeError,
                ValidationError,
                ValueError
            ) as exc:

                last_error = str(exc)

                print(
                    f"Extraction attempt {attempt + 1} failed "
                    f"for {row.ticket_id}: {last_error}"
                )

                messages = list(original_messages)

                messages.append({
                    "role": "assistant",
                    "content": raw if isinstance(raw, str) else ""
                })

                messages.append({
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        f"{last_error}. "
                        "Return a corrected JSON object only. "
                        "Required fields: subscriber_id, category, "
                        "urgency, wants_refund. "
                        "Use an allowed category and urgency from 1 to 5."
                    )
                })

        if not successful:

            records.append({
                "ticket_id": row.ticket_id,
                "subscriber_id": row.subscriber_id,
                "category": None,
                "urgency": None,
                "wants_refund": None,
                "status": "failed",
                "validation_error": last_error
            })

            failed_count += 1

    output_path = OUT / "ticket_extractions.jsonl"

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("\nStructured Extraction Summary")
    print("-----------------------------")
    print(f"Total tickets: {len(tickets)}")
    print(f"Successfully extracted: {successful_count}")
    print(f"Skipped placeholders: {skipped_count}")
    print(f"Failed extractions: {failed_count}")
    print(f"Output saved: {output_path}")

    return records


# --------------------------------------------------
# 7. POLICY DOCUMENT LOADING AND CHUNKING
# --------------------------------------------------

def load_policy_documents():

    docs = []

    policy_files = sorted(POLICIES.glob("*.txt"))

    for path in policy_files:

        text = path.read_text(encoding="utf-8")

        sentences = [
            sentence.strip()
            for sentence in re.split(
                r"(?<=[.!?])\s+",
                text
            )
            if sentence.strip()
        ]

        # Store one complete policy fact per chunk.
        for sentence in sentences:

            docs.append({
                "source": path.name,
                "text": sentence
            })

    print(
        f"\nLoaded {len(docs)} policy chunks "
        f"from {len(policy_files)} documents."
    )

    return docs


# --------------------------------------------------
# 8. CHROMADB RETRIEVER
# --------------------------------------------------

def build_retriever(chunks):

    try:

        import chromadb

    except ImportError as exc:

        raise ImportError(
            "Install ChromaDB using: pip install chromadb"
        ) from exc

    if not chunks:

        raise ValueError(
            "No policy chunks were found."
        )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english"
    )

    matrix = vectorizer.fit_transform(
        [chunk["text"] for chunk in chunks]
    ).toarray().astype("float32")

    client = chromadb.Client()

    collection_name = "tata_play_policy_demo"

    try:

        client.delete_collection(collection_name)

    except Exception:

        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        ids=[
            f"policy_chunk_{i}"
            for i in range(len(chunks))
        ],

        documents=[
            chunk["text"]
            for chunk in chunks
        ],

        metadatas=[
            {"source": chunk["source"]}
            for chunk in chunks
        ],

        embeddings=matrix.tolist()
    )

    print("ChromaDB policy retriever created.")

    return collection, vectorizer


# --------------------------------------------------
# 9. POLICY RETRIEVAL
# --------------------------------------------------

def retrieve(
    collection,
    vectorizer,
    question,
    top_k=4
):

    vector = vectorizer.transform(
        [question]
    ).toarray().astype("float32")[0]

    if not vector.any():

        return []

    result = collection.query(
        query_embeddings=[
            vector.tolist()
        ],

        n_results=min(
            top_k,
            collection.count()
        )
    )

    docs = result.get(
        "documents",
        [[]]
    )[0]

    metas = result.get(
        "metadatas",
        [[]]
    )[0]

    distances = result.get(
        "distances",
        [[]]
    )[0]

    return [
        {
            "text": doc,
            "source": meta["source"],
            "distance": float(distance)
        }

        for doc, meta, distance in zip(
            docs,
            metas,
            distances
        )
    ]


# --------------------------------------------------
# 9A. POLICY QUESTION EXPANSION
# --------------------------------------------------

def expand_policy_question(question):
    """
    Convert common customer expressions into policy terminology.

    This improves retrieval when customers use different words
    from those used in the policy documents.
    """

    expansions = [

        # Recharge and payment terminology.
        (r"top-?up|topped up|top up", "recharge"),
        (r"\bmoney\b", "amount"),
        (r"\bdeducted\b", "debited"),
        (r"\bget it back\b", "returned"),

        # Cash recharge.
        (r"\bcash\b", "cash retail partner bank account"),
        (r"\bshop\b", "retail partner"),

        # Plan changes.
        (
            r"\bcheaper\s+(?:pack|plan)\b",
            "downgrade plan next billing cycle"
        ),
        (r"\bcheaper\b", "downgrade lower price"),
        (r"\blower price\b", "downgrade"),

        # Add-on packs.
        (r"\bextra channel packs\b", "add-on packs"),
        (r"\bat once\b", "at a time"),
        (r"\bkeep\b", "hold"),
        (r"\bback to back\b", "accepted an offer last 180 days another offer"),
        # Auto-renew.
        (r"\bautomatic payment\b", "auto-renew"),
        (r"\bauto payment\b", "auto-renew"),
        (
            r"\bdoes not go through\b",
            "fails failure retry"
        ),

        # Retention offers.
        (r"\blong-term\b", "tenure"),
        (r"\blikely to leave\b", "High risk churn"),
        (r"\bdiscount\b", "loyalty discount"),

        # Technical support.
        (r"\bpicture\b", "signal"),
        (r"\bfreezing\b", "signal loss pixelation"),
        (r"\bbreaking up\b", "signal loss pixelation"),
        (r"\bengineer\b", "technician visit"),
        (r"\bhome visit\b", "technician visit"),

        # Cancellation.
        (r"\bnot sending\b", "not returning"),
        (r"\bnot returning\b", "non-return charge"),
    ]

    expanded = question

    for pattern, replacement in expansions:

        expanded = re.sub(
            pattern,
            replacement,
            expanded,
            flags=re.IGNORECASE
        )

    return expanded


# --------------------------------------------------
# 9B. POLICY RELEVANCE CHECK
# --------------------------------------------------

def policy_term_overlap(question, text):
    """
    Count meaningful word-stem matches between a question
    and an individual policy sentence.

    This helps filter unrelated policy sentences.
    """

    stop_words = {
        "the", "a", "an", "is", "of", "to", "for",
        "in", "on", "how", "what", "when", "who",
        "are", "do", "does", "i", "my", "be",
        "can", "after", "from", "it", "or", "and",
        "at", "by", "which", "why", "if", "than",
        "that", "me", "you", "this", "with",
        "was", "but", "not", "no", "have", "has",
        "will", "would", "could", "should", "their",
        "they", "them", "we", "our", "company"
    }

    def get_terms(value):

        words = re.findall(
            r"[a-z]+",
            value.lower()
        )

        return {
            word[:5]
            for word in words
            if word not in stop_words and len(word) > 2
        }

    question_terms = get_terms(question)
    text_terms = get_terms(text)

    return len(question_terms & text_terms)


# --------------------------------------------------
# 10. POLICY QUESTION ANSWERING
# --------------------------------------------------

def policy_qa(
    collection,
    vectorizer,
    eval_df
):

    rows = []

    system = (
        "POLICY ASSISTANT\n"
        "Answer using only the context supplied by the user. "
        "If the answer is not supported by the context, "
        "say you do not have enough information. "
        "Do not use outside knowledge. "
        "Do not invent policy facts."
    )

    for row in eval_df.itertuples(index=False):

        # Expand customer wording into policy terminology.
        expanded_question = expand_policy_question(
            row.question
        )

        # Retrieve more candidates before filtering.
        hits = retrieve(
            collection,
            vectorizer,
            expanded_question,
            top_k=8
        )

        # Keep chunks that are both vector-relevant
        # and have meaningful term overlap.
        useful = [
            hit for hit in hits
            if (
                hit["distance"] <= 0.92
                and policy_term_overlap(
                    expanded_question,
                    hit["text"]
                ) >= 3
            )
        ]

        # Limit the final context to the best five chunks.
        useful = useful[:5]

        if not useful:

            answer = (
                "I don't have enough information "
                "to answer that."
            )

        else:

            context = "\n".join(
                f"[{hit['source']}] {hit['text']}"
                for hit in useful
            )

            prompt = (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION: {expanded_question}"
            )

            answer = chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=220
            )

        # Expected source and fact.
        expected_file = (
            ""
            if pd.isna(row.expected_file)
            else str(row.expected_file)
        )

        expected_fact = (
            ""
            if pd.isna(row.expected_fact)
            else str(row.expected_fact)
        )

        if expected_file:

            source_found = any(
                expected_file == hit["source"]
                for hit in useful
            )

            fact_found = (
                expected_fact.lower() in answer.lower()
            )

            correct = source_found and fact_found

        else:

            normalized_answer = answer.lower()

            abstention_phrases = [
                "don't have enough information",
                "do not have enough information",
                "not enough information",
                "not provided in the context",
                "cannot determine from the context"
            ]

            correct = any(
                phrase in normalized_answer
                for phrase in abstention_phrases
            )

        rows.append({
            "question": row.question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "retrieved_files": ";".join(
                sorted({
                    hit["source"]
                    for hit in useful
                })
            ),
            "answer": answer,
            "correct": bool(correct)
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT / "rag_eval.csv",
        index=False
    )

    correct_count = int(
        result["correct"].sum()
    )

    print(
        f"\nPolicy RAG evaluation: "
        f"{correct_count}/{len(result)} correct."
    )

    return result


# --------------------------------------------------
# 11. RETENTION BRIEF GENERATION
# --------------------------------------------------


def retention_briefs(priority):

    policy_file = POLICIES / "retention_offers_policy.txt"

    policy_text = policy_file.read_text(encoding="utf-8")

    # Load closure request information from subscriber records.
    subscriber_file = (
        POLICIES.parent / "clean" / "subscribers.csv"
    )

    subscribers = pd.read_csv(
        subscriber_file,
        usecols=["subscriber_id", "closure_request_logged"]
    )

    closure_map = dict(
        zip(
            subscribers["subscriber_id"].astype(str),
            subscribers["closure_request_logged"].fillna("No").astype(str)
        )
    )

    system = (
        "RETENTION BRIEF\n"
        "Create a structured retention recommendation using "
        "the supplied subscriber facts and policy context. "
        "Follow the policy exactly. "
        "Prioritize the 3-or-more failed recharge rule. "
        "Do not invent offers or claim that eligibility is verified "
        "when required information is unavailable. "
        "A closure request can qualify a subscriber for retention "
        "consideration even when the risk band is not High. "
        "Return valid JSON containing subscriber_id, risk_band, "
        "recommended_action, eligibility_reason, eligibility_status, "
        "verification_required, approval_status and policy_source."
    )

    records = []

    for row in priority.head(15).itertuples(index=False):

        subscriber_id = str(row.subscriber_id)
        risk_band = str(row.risk_band)

        closure_request = closure_map.get(
            subscriber_id, "No"
        )

        # Prepare the expected recommendation independently.
        # This acts as a validation check on the model response.
        failed = int(row.failed_recharges_6m)
        tenure = int(row.tenure_months)

        if risk_band == "High":

            if failed >= 3:
                expected_action = (
                    "If eligible, offer an auto-renew setup call "
                    "and a 7 day grace extension."
                )

                reason = (
                    "High-risk subscriber with 3 or more failed "
                    "recharges in the last six months."
                )

            elif tenure >= 12:
                expected_action = (
                    "If eligible, offer a loyalty discount of "
                    "15 percent on the next three recharges."
                )

                reason = (
                    "High-risk subscriber with tenure of at least "
                    "12 months and fewer than 3 failed recharges."
                )

            else:
                expected_action = (
                    "If eligible, offer a free add-on pack for 2 months."
                )

                reason = (
                    "High-risk subscriber with tenure below 12 months "
                    "and fewer than 3 failed recharges."
                )

            eligibility_status = "Pending eligibility verification"

        elif closure_request.strip().lower() in ("yes", "true", "1"):

            expected_action = (
                "Refer to the retention desk for an individual offer "
                "assessment. The policy does not specify a standard "
                "offer for this case."
            )

            reason = "Subscriber has a logged closure request."

            eligibility_status = (
                "Manual retention desk assessment required"
            )

        else:

            expected_action = (
                "No retention offer applies; continue monitoring."
            )

            reason = (
                "Subscriber does not meet the available retention criteria."
            )

            eligibility_status = "No offer recommended"

        # Send all available business and risk information.
        prompt = (
            f"subscriber_id: {subscriber_id}\n"
            f"risk_band: {risk_band}\n"
            f"segment: {row.segment}\n"
            f"churn_probability: {float(row.churn_probability):.4f}\n"
            f"predicted_next_cycle_recharge_inr: "
            f"{float(row.predicted_next_cycle_recharge_inr):.2f}\n"
            f"revenue_at_risk_inr: "
            f"{float(row.revenue_at_risk_inr):.2f}\n"
            f"retention_rank: {int(row.retention_rank)}\n"
            f"tenure_months: {tenure}\n"
            f"failed_recharges_6m: {failed}\n"
            f"closure_request_logged: {closure_request}\n"
            f"POLICY CONTEXT:\n"
            f"[{policy_file.name}] {policy_text}"
        )

        raw = chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            max_tokens=350
        )

        try:

            item = safe_json_loads(raw)

            if not isinstance(item, dict):
                raise ValueError(
                    "Retention response must be a JSON object."
                )

        except (json.JSONDecodeError, ValueError, TypeError):

            item = {}

        # Validate the response against the original subscriber record.
        # Do not trust the model to supply these values correctly.
        item["subscriber_id"] = subscriber_id
        item["risk_band"] = risk_band

        # Enforce the policy-based recommendation.
        if item.get("recommended_action") != expected_action:
            item["recommended_action"] = expected_action

        item["eligibility_reason"] = reason
        item["eligibility_status"] = eligibility_status

        item["verification_required"] = (
            "Verify whether an offer was accepted in the last 180 days, "
            "whether another offer is active, and whether a coupon "
            "is active before proceeding."
        )

        if eligibility_status == "No offer recommended":
            item["approval_status"] = "Not applicable"
        else:
            item["approval_status"] = (
                "Pending retention desk approval"
            )

        item["policy_source"] = policy_file.name

        # Add the business information from the original priority record.
        item["segment"] = str(row.segment)
        item["churn_probability"] = float(row.churn_probability)
        item["predicted_next_cycle_recharge_inr"] = float(
            row.predicted_next_cycle_recharge_inr
        )
        item["revenue_at_risk_inr"] = float(row.revenue_at_risk_inr)
        item["retention_rank"] = int(row.retention_rank)

        records.append(item)

    output_path = OUT / "retention_briefs.jsonl"

    with output_path.open("w", encoding="utf-8") as file:

        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print(
        f"\nRetention briefs generated: {len(records)}"
    )

    return records

# --------------------------------------------------
# 12. MAIN EXECUTION
# --------------------------------------------------

def main():

    required_files = [
        RAW / "tickets.csv",
        RAW / "few_shot_examples.csv",
        RAW / "policy_eval.csv",
        OUT / "retention_priority.csv"
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Missing required file: "
                f"{path.relative_to(ROOT)}"
            )

    print("=" * 55)
    print("TATA PLAY SUPPORT COPILOT")
    print("=" * 55)

    # Reset mock counter before every independent run.
    mock_llm.reset()

    tickets = pd.read_csv(
        RAW / "tickets.csv"
    )

    examples = pd.read_csv(
        RAW / "few_shot_examples.csv"
    )

    eval_df = pd.read_csv(
        RAW / "policy_eval.csv"
    ).fillna("")

    priority = pd.read_csv(
        OUT / "retention_priority.csv"
    )

    print(
        f"\nTickets loaded: {len(tickets)}"
    )

    # Step 1: Classification.
    print("\nSTEP 1: TICKET CLASSIFICATION")

    classify_tickets(
        tickets,
        examples
    )

    # Step 2: Structured extraction.
    print("\nSTEP 2: STRUCTURED EXTRACTION")

    extract_tickets(tickets)

    # Step 3: Load policies.
    print("\nSTEP 3: POLICY DOCUMENT PROCESSING")

    chunks = load_policy_documents()

    # Step 4: Build ChromaDB.
    print("\nSTEP 4: BUILD POLICY RETRIEVER")

    collection, vectorizer = build_retriever(
        chunks
    )

    # Step 5: Policy question answering.
    print("\nSTEP 5: POLICY QUESTION ANSWERING")

    policy_qa(
        collection,
        vectorizer,
        eval_df
    )

    # Step 6: Retention briefs.
    print("\nSTEP 6: RETENTION BRIEF GENERATION")

    retention_briefs(
        priority
    )

    print("\n" + "=" * 55)
    print("PART D EXECUTION COMPLETED")
    print("=" * 55)

    print("\nGenerated output files:")

    output_files = [
        "ticket_classification.csv",
        "ticket_classification_metrics.json",
        "ticket_extractions.jsonl",
        "rag_eval.csv",
        "retention_briefs.jsonl"
    ]

    for filename in output_files:

        print(
            f" - outputs/{filename}"
        )


if __name__ == "__main__":
    main()
