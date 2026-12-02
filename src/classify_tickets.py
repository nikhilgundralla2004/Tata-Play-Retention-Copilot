"""Part D task 2: weak, zero-shot and few-shot ticket classification."""
import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import llm_client
import mock_llm
from chain_utils import run_llm
from llm_client import ROOT

LABELS = ["billing", "signal", "plan_change", "cancellation"]
WEAK = "TICKET CLASSIFIER. Classify the ticket."
ZERO_SHOT = (
    "TICKET CLASSIFIER. You are a support-desk triage assistant for a satellite TV company. "
    "Your task is to classify the customer's ticket. "
    "The only allowed labels are: billing, signal, plan_change, cancellation. "
    "Respond with only the label. Do not create new labels."
)


def few_shot_prompt():
    """The strong prompt plus the 13 supplied examples in 'Ticket:/Label:' form."""
    examples = pd.read_csv(ROOT / "data" / "raw" / "few_shot_examples.csv")
    block = "\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for r in examples.itertuples())
    return f"{ZERO_SHOT}\n\nExamples:\n{block}"


def classify(system_prompt, texts):
    """Run one system prompt over all texts; return replies and recovered 429s."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", "{system}"), ("human", "{ticket}")]
    ).partial(system=system_prompt)
    chain = prompt | run_llm | StrOutputParser()

    mock_llm.reset()
    llm_client.reset_stats()
    replies = [chain.invoke({"ticket": text}).strip() for text in texts]
    return replies, llm_client.STATS["rate_limited"]


def main():
    """Compare the three prompts and save outputs/ticket_classification.csv."""
    tickets = pd.read_csv(ROOT / "data" / "raw" / "tickets.csv")
    readable = tickets[tickets["text"].str.strip() != "..."].copy()
    print("Readable tickets:", len(readable))

    for name, system in [("weak", WEAK), ("zero_shot", ZERO_SHOT), ("few_shot", few_shot_prompt())]:
        replies, recovered = classify(system, readable["text"])
        readable[name] = replies
        valid = int(readable[name].isin(LABELS).sum())
        correct = int((readable[name] == readable["true_category"]).sum())
        print(f"{name}: valid {valid}/{len(readable)}, correct {correct} "
              f"({correct / len(readable):.2%}), rate limits recovered {recovered}")

    readable[["ticket_id", "true_category", "zero_shot", "few_shot"]].to_csv(
        ROOT / "outputs" / "ticket_classification.csv", index=False
    )
    wrong = readable[readable["few_shot"] != readable["true_category"]]
    print("\nFew-shot errors:")
    for row in wrong.itertuples():
        print(f"{row.ticket_id} true={row.true_category} predicted={row.few_shot} :: {row.text}")


if __name__ == "__main__":
    main()
