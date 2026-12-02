"""The plain function that sits between a LangChain prompt and its parser."""
from llm_client import call_llm

ROLES = {"system": "system", "human": "user", "ai": "assistant"}


def to_dicts(prompt_value):
    """Convert a LangChain prompt value into chat-completion message dicts."""
    return [{"role": ROLES[m.type], "content": m.content} for m in prompt_value.to_messages()]


def run_llm(prompt_value):
    """Call the model with a prompt value and return the reply text."""
    return call_llm(to_dicts(prompt_value))
