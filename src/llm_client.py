"""Shared LLM client supporting the supplied offline mock and an optional live API."""

import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
MOCK_URL = mock_llm.URL
LIVE_URL = os.getenv(
    "LLM_API_URL",
    "https://openrouter.ai/api/v1/chat/completions"
)


def call_llm(messages, temperature=0, max_tokens=300):
    """Call the configured chat endpoint, retrying HTTP 429 responses up to three times."""
    mode = os.getenv("LLM_MODE", "mock").strip().lower()

    if mode not in {"mock", "live"}:
        raise ValueError("LLM_MODE must be either 'mock' or 'live'.")

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if mode == "mock":
        url = MOCK_URL
        headers = {
            "Authorization": "Bearer local-demo-token",
            "Content-Type": "application/json",
        }
        post = mock_llm.post
    else:
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY is required when LLM_MODE=live."
            )

        try:
            import requests
        except ImportError as exc:
            raise ImportError(
                "Install requests to use live mode: pip install requests"
            ) from exc

        url = LIVE_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        post = requests.post

    for attempt in range(4):
        response = post(
            url,
            headers=headers,
            json=payload,
            timeout=60,
        )

        if response.status_code == 429:
            if attempt == 3:
                raise RuntimeError(
                    "LLM request failed: HTTP 429 after three retries."
                )

            time.sleep(0.05 * (2 ** attempt))
            continue

        if response.status_code != 200:
            raise RuntimeError(
                f"LLM request failed: HTTP {response.status_code}: "
                f"{response.text}"
            )

        body = response.json()
        choice = body["choices"][0]

        if choice.get("finish_reason") == "length":
            raise RuntimeError(
                "LLM response was truncated. Increase max_tokens."
            )

        content = choice["message"]["content"]

        if not isinstance(content, str):
            raise TypeError("LLM response content must be a string.")

        return content

    raise RuntimeError("LLM request failed unexpectedly.")
