"""Part D task 3: validated ticket extraction with retry and manual review."""
import json
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import llm_client
import mock_llm
from chain_utils import run_llm
from llm_client import ROOT

MAX_RETRIES = 2


class TicketRecord(BaseModel):
    """Structured fields extracted from one support ticket."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def show_pydantic_behaviour():
    """Three hand-made inputs: one coercion and two validation errors."""
    base = {"subscriber_id": None, "category": "billing", "urgency": 2, "wants_refund": False}
    coerced = TicketRecord(**{**base, "urgency": "3"})
    print('urgency="3" ->', repr(coerced.urgency))
    for change in ({"urgency": 9}, {"category": "refund"}):
        try:
            TicketRecord(**{**base, **change})
        except ValidationError as error:
            first = error.errors()[0]
            print(change, "-> field:", first["loc"][0], "| type:", first["type"])


def failure_kind(reply, ticket):
    """Label a failed first reply for the report."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return "not JSON: unreadable ticket" if ticket.strip() == "..." else "not JSON: chatty wrapper"
    if not 1 <= data.get("urgency", 1) <= 5:
        return "schema: urgency out of range"
    return "schema: category not allowed"


def extract(ticket, prompt, parser, failures):
    """Return (record or None, attempts), feeding errors back on each retry."""
    messages = prompt.format_messages(ticket=ticket)
    for attempt in range(1, MAX_RETRIES + 2):
        reply = run_llm(ChatPromptValue(messages=messages))
        try:
            return parser.parse(reply), attempt
        except OutputParserException as error:
            if attempt == 1:
                failures[failure_kind(reply, ticket)] += 1
            messages = messages + [
                AIMessage(content=reply),
                HumanMessage(content=f"VALIDATION ERROR: {error}"),
            ]
    return None, MAX_RETRIES + 1


def main():
    """Process all 150 tickets and save outputs/ticket_extractions.jsonl."""
    show_pydantic_behaviour()

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract the fields from the ticket.\n{format_instructions}"),
        ("human", "{ticket}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(ROOT / "data" / "raw" / "tickets.csv")
    failures, rows = Counter(), []
    mock_llm.reset()
    llm_client.reset_stats()

    for ticket in tickets.itertuples():
        record, attempts = extract(ticket.text, prompt, parser, failures)
        rows.append({
            "ticket_id": ticket.ticket_id,
            "status": "valid" if record else "manual_review",
            "attempts": attempts,
            "record": json.loads(record.model_dump_json()) if record else None,
        })

    with open(ROOT / "outputs" / "ticket_extractions.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)

    records = [row["record"] for row in rows if row["record"]]
    print("Valid on first attempt:", sum(r["status"] == "valid" and r["attempts"] == 1 for r in rows))
    print("Valid after one retry:", sum(r["status"] == "valid" and r["attempts"] == 2 for r in rows))
    print("Manual review:", sum(r["status"] == "manual_review" for r in rows))
    print("First-attempt failures:", sum(failures.values()), dict(failures))
    print("Rate limits recovered:", llm_client.STATS["rate_limited"])
    print("wants_refund true:", sum(r["wants_refund"] for r in records))
    print("subscriber_id null:", sum(r["subscriber_id"] is None for r in records))


if __name__ == "__main__":
    main()
