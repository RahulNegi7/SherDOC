import pytest

from sherdoc import RAGPipeline
from sherdoc.filters import SearchFilter, parse_pages


class CountingEmbedder:
    """Wraps the real embedder and counts the texts it is given."""

    def __init__(self, inner):
        self.inner, self.name, self.count = inner, inner.name, 0

    def embed(self, texts):
        self.count += len(texts)
        return self.inner.embed(texts)


def open_index(folder, *paths, **settings):
    """A new pipeline on the same folder, as if the program had been restarted."""
    pipe = RAGPipeline(embedder="hashing", llm="stub", index_dir=str(folder / "index"), **settings)
    pipe.embedder = CountingEmbedder(pipe.embedder)
    pipe.ingest(*map(str, paths))
    return pipe


@pytest.fixture
def files(tmp_path):
    tea, coffee = tmp_path / "tea.txt", tmp_path / "coffee.txt"
    tea.write_text("Green tea needs water at 75 degrees.")
    coffee.write_text("Coffee needs water at 94 degrees.")
    return tea, coffee


def test_second_start_embeds_nothing_and_finds_the_same(tmp_path, files):
    first = open_index(tmp_path, *files)
    second = open_index(tmp_path, *files)
    assert first.embedder.count == 2 and second.embedder.count == 0
    assert second.new_files == []
    for mode in ("dense", "bm25", "hybrid"):
        assert second.retriever.search("green tea", mode=mode) == first.retriever.search("green tea", mode=mode)


def test_saved_files_can_be_searched_without_naming_them(tmp_path, files):
    open_index(tmp_path, *files)
    assert {c.source for c in open_index(tmp_path).chunks} == {"tea.txt", "coffee.txt"}


def test_edited_file_replaces_its_old_chunks(tmp_path, files):
    tea, _ = files
    tea.write_text("old words " * 500)
    assert len(open_index(tmp_path, *files).chunks) > 2
    tea.write_text("White tea needs water at 80 degrees.")
    pipe = open_index(tmp_path, *files)
    assert pipe.new_files == ["tea.txt"]  # coffee.txt did not change
    assert [c.text for c in pipe.chunks if c.source == "tea.txt"] == ["White tea needs water at 80 degrees."]


def test_half_saved_file_is_indexed_again(tmp_path, files):
    tea, _ = files
    tea.write_text("many words here " * 200)
    pipe = open_index(tmp_path, tea)
    total = len(pipe.chunks)
    pipe.store.collection.delete(ids=["tea.txt:1"])  # as if saving had been interrupted
    again = open_index(tmp_path, tea)
    assert again.new_files == ["tea.txt"] and len(again.chunks) == total


def test_other_chunk_settings_get_their_own_index(tmp_path, files):
    open_index(tmp_path, *files)
    pipe = open_index(tmp_path, files[0], chunk_size=400, overlap=60)
    assert pipe.embedder.count == 1 and len(pipe.chunks) == 1


def test_empty_index_gives_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        open_index(tmp_path)


@pytest.fixture(params=["memory", "chroma"])
def many_pages(request, tmp_path):
    """30 near-identical one-chunk files; only the last one is on the topic 'zebra'."""
    paths = []
    for i in range(30):
        path = tmp_path / f"f{i}.txt"
        path.write_text(f"water degrees note {i}" if i else "water zebra unrelated filler text")
        paths.append(path)
    if request.param == "chroma":
        return open_index(tmp_path, *paths)
    pipe = RAGPipeline(embedder="hashing", llm="stub")
    pipe.ingest(*map(str, paths))
    return pipe


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_filter_runs_before_top_k(many_pages, mode):
    # Unfiltered, f0.txt is far down the list for this question, so filtering a top 1 would lose it.
    question = "water degrees note"
    assert many_pages.retriever.search(question, k=1, mode=mode)[0].source != "f0.txt"
    found = many_pages.retriever.search(question, k=1, mode=mode, search_filter=SearchFilter(["f0.txt"]))
    assert [c.source for c in found] == ["f0.txt"]


def test_both_forms_of_the_filter_agree(tmp_path):
    from sherdoc.chunking import Chunk
    from sherdoc.store import ChromaStore
    import numpy as np

    store = ChromaStore(str(tmp_path), "pages")
    for source in ("a.pdf", "b.pdf"):
        chunks = [Chunk(i, f"{source} page {i + 1}", source, i + 1) for i in range(6)]
        store.save_file(source, "hash", chunks, np.eye(6, dtype=np.float32))
    chunks = store.load_chunks()
    filters = [SearchFilter(), SearchFilter(["a.pdf"]), SearchFilter(first_page=5), SearchFilter(last_page=2),
               SearchFilter(["b.pdf"], 2, 4), SearchFilter(["missing.pdf"])]
    for search_filter in filters:
        from_chroma = store.search(np.ones(6, dtype=np.float32), 12, search_filter)
        assert set(from_chroma) == {c.id for c in chunks if search_filter.matches(c)}


def test_filter_that_matches_nothing_is_explained(tmp_path, files):
    answer = open_index(tmp_path, *files).ask("tea?", search_filter=SearchFilter(first_page=9))
    assert answer.refused and "filter" in answer.problems[0]


def test_parse_pages():
    assert parse_pages("13") == (13, 13) and parse_pages("10-20") == (10, 20)
    for bad in ("20-10", "ten", "-5"):
        with pytest.raises(ValueError):
            parse_pages(bad)
