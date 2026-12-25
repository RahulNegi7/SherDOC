"""Check the form of an LLM answer: did it refuse, and do its citations exist?

These checks cannot tell whether a passage really supports the sentence that cites it.
"""
import re

from .prompting import REFUSAL

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 2]


def cited_numbers(text: str) -> list[int]:
    """Every passage number cited in the answer, without repeats, smallest first."""
    numbers = {int(n) for group in CITATION.findall(text) for n in group.split(",")}
    return sorted(numbers)


def is_refusal(text: str) -> bool:
    """True only if the refusal sentence is the whole answer. Models may use a curly
    apostrophe or leave out the full stop, so those differences are ignored."""
    def simplify(s: str) -> str:
        return s.replace("\u2019", "'").strip().rstrip(".").lower()
    return simplify(text) == simplify(REFUSAL)


def find_problems(text: str, passage_count: int, cut_off: bool) -> list[str]:
    """Problems worth showing to the user. An empty list means the form is fine, not that the answer is true."""
    problems = []
    if cut_off:
        problems.append("The answer was cut off. Raise the max-token limit.")
    if not text:
        problems.append("The model returned no text.")
    if not text or is_refusal(text):
        return problems  # there are no citations to check
    cited = cited_numbers(text)
    missing = [n for n in cited if not 1 <= n <= passage_count]
    if not cited:
        problems.append("The answer cites no passage, so it cannot be checked against the document.")
    if missing:
        problems.append(f"The answer cites passages that do not exist: {missing}.")
    if REFUSAL.rstrip(".").lower() in text.replace("\u2019", "'").lower():
        # Small models sometimes answer and then add the refusal sentence as well.
        problems.append("The answer also says it does not know, so check it against the passages.")
    return problems
