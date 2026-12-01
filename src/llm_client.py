"""Shared offline chat-completion client with 429 retry handling."""
import time
import mock_llm

URL = mock_llm.URL
MODEL = "tata-play-mock-model"
HEADERS = {
    "Authorization": "Bearer local-demo-token",
    "Content-Type": "application/json"
}


def chat(messages, max_tokens=300, retries=3):
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens
    }
    for attempt in range(retries + 1):
        response = mock_llm.post(URL, headers=HEADERS, json=payload, timeout=30)
        if response.status_code == 429:
            if attempt >= retries:
                raise RuntimeError("Mock LLM remained rate limited after retries.")
            # The mock specifically makes an immediate retry succeed.
            continue
        if response.status_code != 200:
            raise RuntimeError(
                f"Mock LLM returned HTTP {response.status_code}: {response.text}"
            )
        body = response.json()
        choice = body["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError("LLM response was truncated; increase max_tokens.")
        return choice["message"]["content"]
    raise RuntimeError("LLM request failed.")
