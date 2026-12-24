import json
from pathlib import Path

from sherdoc.chunk_experiment import run_setting, take_within_budget
from sherdoc.chunking import Chunk
from sherdoc.embeddings import get_embedder
from sherdoc.evaluate import contains_snippet
from sherdoc.loaders import load_document

SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"


def test_snippet_match_survives_pdf_line_breaks_and_hyphens():
    assert contains_snippet("Nonethe-\nless, regularly\nassessing risk", "nonetheless, regularly assessing")
    assert not contains_snippet("regularly assessing cost", "regularly assessing risk")


def test_budget_keeps_only_chunks_that_fit():
    ranked = [Chunk(i, "x" * 100, "a.txt", 1) for i in range(5)]
    assert len(take_within_budget(ranked, 250)) == 2


def test_run_setting_counts_answers_no_chunk_can_hold():
    pages = load_document(str(SAMPLES / "coffee_guide.md"))
    question = {"question": "Which grind suits a French press?",
                "answer_snippet": "French press needs a coarse grind"}
    embedder = get_embedder("hashing")
    # The answer is 33 characters, so 20-character chunks can never hold it.
    assert run_setting(pages, [question], embedder, 20, 0, "bm25")["cut"] == 1
    result = run_setting(pages, [question], embedder, 400, 60, "bm25")
    assert result["cut"] == 0 and result["top_hits"] == 1


def test_nist_questions_have_the_needed_fields():
    path = SAMPLES.parent / "eval" / "nist_ai_rmf_questions.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    assert len(items) == 20
    assert all(item["question"] and item["answer_snippet"] for item in items)
