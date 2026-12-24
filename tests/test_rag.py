import json
from pathlib import Path

from sherdoc import RAGPipeline
from sherdoc.chunking import chunk_pages
from sherdoc.evaluate import evaluate
from sherdoc.loaders import Page, load_document
from sherdoc.retrieval import rrf

ROOT = Path(__file__).resolve().parent.parent
DOC = str(ROOT / "sample_docs" / "coffee_guide.md")


def numbered_words_page():
    # Every word is unique, so a match between two chunks can only come from overlap.
    return Page(" ".join(f"word{i}" for i in range(300)), "a.txt", 1)


def test_each_chunk_starts_with_the_end_of_the_previous_one():
    chunks = chunk_pages([numbered_words_page()], chunk_size=400, overlap=80)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 + 80 for c in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        # Check 60 of the 80 characters, because strip() can remove spaces at the edges.
        assert previous.text[-60:] in current.text[:80]


def test_zero_overlap_repeats_nothing():
    page = numbered_words_page()
    chunks = chunk_pages([page], chunk_size=400, overlap=0)
    assert all(len(c.text) <= 400 for c in chunks)
    # Joining the chunks gives back the original text: nothing lost, nothing repeated.
    assert " ".join(c.text for c in chunks) == page.text


def test_chunk_keeps_metadata():
    chunks = chunk_pages([Page("hello world. " * 100, "doc.pdf", 7)], 200, 20)
    assert {c.page for c in chunks} == {7} and {c.source for c in chunks} == {"doc.pdf"}


def test_rrf_prefers_items_ranked_high_in_both():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert [i for i, _ in fused][:2] == [1, 3]


def test_unsupported_file_type_rejected(tmp_path):
    f = tmp_path / "x.docx"
    f.write_text("x")
    try:
        load_document(str(f))
        assert False
    except ValueError as e:
        assert "Unsupported" in str(e)


def test_end_to_end_retrieval_and_stub_answer():
    pipe = RAGPipeline(embedder="hashing", llm="stub", chunk_size=400, overlap=60)
    assert pipe.ingest(DOC) > 3
    ans = pipe.ask("What temperature should the water be?")
    assert any("92 and 96" in c.text for c in ans.sources)
    # The stub repeats passage 1, which shows that the passages reach the LLM.
    assert ans.sources[0].text[:40].replace("\n", " ") in ans.text


def test_eval_runs_and_hybrid_is_reasonable():
    pipe = RAGPipeline(embedder="hashing", llm="stub", chunk_size=400, overlap=60)
    pipe.ingest(DOC)
    items = json.load(open(ROOT / "sample_docs" / "coffee_eval.json"))
    res = evaluate(pipe, items, k=3)
    assert set(res) == {"dense", "bm25", "hybrid"}
    assert res["hybrid"]["hit@3"] >= 0.75
