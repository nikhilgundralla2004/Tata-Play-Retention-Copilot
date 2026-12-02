"""Write a script's measured results into its marked block in README.md."""
import re

from llm_client import ROOT


def update_readme(tag, markdown):
    """Replace the text between <!-- TAG:START --> and <!-- TAG:END -->."""
    path = ROOT / "README.md"
    start, end = f"<!-- {tag}:START -->", f"<!-- {tag}:END -->"
    text = path.read_text(encoding="utf-8")
    pattern = re.escape(start) + r".*?" + re.escape(end)
    block = f"{start}\n{markdown}\n{end}"
    new_text, count = re.subn(pattern, lambda _: block, text, flags=re.S)
    if count != 1:
        raise ValueError(f"README.md needs exactly one {tag} block.")
    path.write_text(new_text, encoding="utf-8")
