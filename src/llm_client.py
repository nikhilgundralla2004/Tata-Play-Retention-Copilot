"""Chat-completion client: offline mock by default, real endpoint with LLM_MODE=live."""
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mock_llm  # noqa: E402  (supplied file at the repository root)

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3
STATS = {"rate_limited": 0, "length": 0, "last_finish_reason": None}


class LLMError(RuntimeError):
    """A failed chat-completion request, carrying the HTTP status code."""

    def __init__(self, status_code, detail):
        """Build a readable message from the status code and response body."""
        super().__init__(f"LLM request failed with HTTP {status_code}: {detail}")
        self.status_code = status_code


def reset_stats():
    """Clear the retry and finish_reason counters."""
    STATS.update(rate_limited=0, length=0, last_finish_reason=None)


def _transport():
    """Return (post function, API key) for the mode selected by LLM_MODE."""
    if os.getenv("LLM_MODE", "").lower() != "live":
        return mock_llm.post, "offline-mock"
    import requests

    key = os.getenv("LLM_API_KEY")
    if not key:
        raise RuntimeError("Set the LLM_API_KEY environment variable for live mode.")
    return requests.post, key


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send messages and return the reply text.

    Retries only HTTP 429, at most 3 times, waiting BASE_DELAY * 2**n seconds.
    Any other non-200 status raises LLMError at once. A reply cut off by
    max_tokens is still returned, and noted in the log and in STATS.
    """
    post, key = _transport()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        response = post(mock_llm.URL, headers=headers, json=payload, timeout=60)
        if response.status_code != 429 or attempt == MAX_RETRIES:
            break
        STATS["rate_limited"] += 1
        time.sleep(BASE_DELAY * 2 ** attempt)

    if response.status_code != 200:
        raise LLMError(response.status_code, response.text)

    choice = response.json()["choices"][0]
    STATS["last_finish_reason"] = choice["finish_reason"]
    if choice["finish_reason"] == "length":
        STATS["length"] += 1
        logging.warning("Reply was cut off (finish_reason='length').")
    return choice["message"]["content"]
