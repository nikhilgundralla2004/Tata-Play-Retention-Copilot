"""Part D task 1: the four client demonstrations."""
import llm_client
import mock_llm
from llm_client import call_llm


def main():
    """Show 401/404, truncation, statelessness and rate-limit recovery."""
    hello = [{"role": "user", "content": "Hello"}]
    payload = {"model": llm_client.MODEL, "messages": hello}
    auth = {"Authorization": "Bearer demo"}

    mock_llm.reset()
    print("(a) no Authorization header:", mock_llm.post(mock_llm.URL, headers={}, json=payload).status_code)
    mock_llm.reset()
    print("(a) wrong URL:", mock_llm.post(mock_llm.URL + "/wrong", headers=auth, json=payload).status_code)

    mock_llm.reset()
    llm_client.reset_stats()
    text = call_llm(hello, max_tokens=3)
    print("(b) finish_reason:", llm_client.STATS["last_finish_reason"], "| text:", repr(text))

    question = {"role": "user", "content": "What is my name?"}
    mock_llm.reset()
    print("(c) alone:", call_llm([question]))
    mock_llm.reset()
    print("(c) with history:", call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        question,
    ]))

    mock_llm.reset()
    llm_client.reset_stats()
    for _ in range(30):
        call_llm(hello)
    print("(d) rate limits recovered:", llm_client.STATS["rate_limited"],
          "| total post calls:", mock_llm._state["calls"])


if __name__ == "__main__":
    main()
