"""Part D task 5: retention briefs for the 15 priority subscribers."""
import json
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from features import MODEL_FEATURES, build_feature_frame
from llm_client import ROOT, call_llm  # puts the repo root on sys.path
import mock_llm
from rag import POLICY_DIR, format_context, retrieve
from readme_tools import update_readme

DB = ROOT / "data" / "tataplay.db"
OUT = ROOT / "outputs"
SYSTEM = (
    "RETENTION BRIEF. Reply with one JSON object only, with the keys subscriber_id, "
    "risk_band, recommended_action and policy_source. Use only the policy context."
)
MAX_RETRIES = 2


class RetentionBrief(BaseModel):
    """The validated reply for one subscriber."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def risk_band(probability):
    """High from 0.40, Medium from 0.20, otherwise Low."""
    if probability >= 0.40:
        return "High"
    return "Medium" if probability >= 0.20 else "Low"


def expected_offer(band, tenure, failed):
    """The offer the retention policy requires, used to check each brief."""
    if band != "High":
        return "No retention offer"
    if failed >= 3:
        return "auto-renew setup call"
    return "loyalty discount of 15 percent" if tenure >= 12 else "free add-on pack"


@lru_cache(maxsize=None)
def load_inputs():
    """Saved model, priority probabilities and segment names."""
    return (
        joblib.load(OUT / "churn_model.joblib"),
        pd.read_csv(OUT / "retention_priority.csv").set_index("subscriber_id"),
        pd.read_csv(OUT / "segments.csv").set_index("subscriber_id"),
    )


def read_database(subscriber_id):
    """Return (tenure, failed recharges, subscriber row, recharge rows) via SQL."""
    with closing(sqlite3.connect(DB)) as connection:
        facts = connection.execute(
            """SELECT s.tenure_months,
                      COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0)
               FROM subscribers s
               LEFT JOIN recharges r
                 ON r.subscriber_id = s.subscriber_id
                AND date(r.recharge_date) BETWEEN '2025-10-01' AND '2026-03-31'
               WHERE s.subscriber_id = ?
               GROUP BY s.subscriber_id, s.tenure_months""",
            (subscriber_id,),
        ).fetchone()
        if facts is None:
            raise KeyError(f"Unknown subscriber: {subscriber_id}")
        subscriber = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?", connection, params=(subscriber_id,))
        recharges = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ?", connection, params=(subscriber_id,))
    return int(facts[0]), int(facts[1]), subscriber, recharges


def generate(messages, subscriber_id, band):
    """Parse and check the reply, retrying with the error; None if it never passes."""
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    policy_files = {path.name for path in POLICY_DIR.glob("*.txt")}
    for _ in range(MAX_RETRIES + 1):
        reply = call_llm(messages)
        try:
            brief = parser.parse(reply)
            if brief.subscriber_id != subscriber_id or brief.risk_band != band:
                raise ValueError("subscriber_id or risk_band differs from the facts sent")
            if brief.policy_source not in policy_files:
                raise ValueError(f"policy_source is not a real policy file: {brief.policy_source}")
            return brief
        except (OutputParserException, ValueError) as error:
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"VALIDATION ERROR: {error}"},
            ]
    return None


def build_brief(subscriber_id):
    """Collect facts, re-score, retrieve policy and write one validated brief."""
    model, priority, segments = load_inputs()
    tenure, failed, subscriber, recharges = read_database(subscriber_id)

    features = build_feature_frame(subscriber, recharges)[MODEL_FEATURES]
    features = features.replace({None: np.nan})
    probability = float(priority.loc[subscriber_id, "churn_probability"])
    rescored = float(model.predict_proba(features)[0, 1])
    assert round(rescored, 4) == round(probability, 4), f"{subscriber_id}: scores differ"

    band = risk_band(probability)
    segment = segments.loc[subscriber_id, "segment_name"]
    hits = retrieve(
        f"retention offer for a {band} risk subscriber with {tenure} months tenure "
        f"and {failed} failed recharges"
    )
    user = (
        f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\n"
        f"tenure_months: {tenure}\nfailed_recharges_6m: {failed}\nsegment: {segment}\n\n"
        f"POLICY CONTEXT:\n{format_context(hits)}"
    )
    brief = generate(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        subscriber_id, band,
    )
    follows_rule = bool(brief) and expected_offer(band, tenure, failed).lower() in brief.recommended_action.lower()
    return {
        "subscriber_id": subscriber_id,
        "status": "valid" if brief else "manual_review",
        "facts": {
            "churn_probability": probability, "risk_band": band, "tenure_months": tenure,
            "failed_recharges_6m": failed, "segment": segment,
        },
        "follows_rule": follows_rule,
        "brief": brief.model_dump() if brief else None,
    }


def main():
    """Build all 15 briefs, save them and update the README."""
    mock_llm.reset()
    results = [build_brief(sid) for sid in load_inputs()[1].index]
    with open(OUT / "retention_briefs.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(item) + "\n" for item in results)

    bands = Counter(r["facts"]["risk_band"] for r in results)
    actions = Counter(r["brief"]["recommended_action"] for r in results if r["brief"])
    lines = [
        f"- Valid briefs: {sum(r['status'] == 'valid' for r in results)} of {len(results)}",
        f"- Briefs that follow the policy rule: {sum(r['follows_rule'] for r in results)} of {len(results)}",
        "- Per risk band: " + ", ".join(f"{band} {count}" for band, count in sorted(bands.items())),
        "", "| Recommended action | Briefs |", "|---|---:|",
        *[f"| {action} | {count} |" for action, count in actions.most_common()],
        "", "| Subscriber | Probability | Band | Tenure | Failed | Recommended action | Source |",
        "|---|---:|---|---:|---:|---|---|",
    ]
    for r in results:
        f, b = r["facts"], r["brief"] or {}
        lines.append(
            f"| {r['subscriber_id']} | {f['churn_probability']:.3f} | {f['risk_band']} | "
            f"{f['tenure_months']} | {f['failed_recharges_6m']} | "
            f"{b.get('recommended_action', 'manual review')} | {b.get('policy_source', '-')} |"
        )
    report = "\n".join(lines)
    update_readme("BRIEFS", report)
    print(report)


if __name__ == "__main__":
    main()
