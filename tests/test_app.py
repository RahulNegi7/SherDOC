"""Runs the real app.py without a browser, using Streamlit's own test tool."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import sherdoc.embeddings
import sherdoc.llm
import sherdoc.pipeline
from sherdoc.llm import GeminiLLM, LLMError, LLMReply, StubLLM
from sherdoc.pipeline import RAGPipeline

APP = str(Path(__file__).parent.parent / "app.py")
SAMPLE = str(Path(__file__).parent.parent / "sample_docs" / "coffee_guide.md")


class FakeLLM(StubLLM):
    """Streams the given pieces. An exception in the list is raised at that point."""

    def __init__(self, *pieces):
        self.pieces = pieces

    def stream(self, system, prompt):
        for piece in self.pieces:
            if isinstance(piece, Exception):
                raise piece
            yield LLMReply(piece)


@pytest.fixture
def open_app(monkeypatch):
    """Returns a function that opens the page as a new visitor."""
    hashing = sherdoc.embeddings.HashingEmbedder()
    monkeypatch.setattr(sherdoc.embeddings, "get_embedder", lambda name: hashing)
    monkeypatch.setattr(sherdoc.llm, "ollama_is_running", lambda: False)
    st.cache_resource.clear()

    def open_with(*pieces):
        monkeypatch.setattr(sherdoc.pipeline, "get_llm", lambda name, **options: FakeLLM(*pieces))
        return AppTest.from_file(APP, default_timeout=30).run()

    yield open_with
    st.cache_resource.clear()


def ask_sample(app, question="What temperature should the water be?"):
    app.button[0].click().run()
    return app.chat_input[0].set_value(question).run()


def all_text(app):
    return " ".join(m.value for m in app.markdown)


def test_answer_and_passages_are_shown(open_app):
    app = ask_sample(open_app("Between 92 and ", "96 degrees [1]."))
    assert not app.exception and not app.warning and not app.error
    assert "Between 92 and 96 degrees [1]." in all_text(app)
    assert "**[1] page 1** (cited)" in all_text(app)
    assert "Passages the model read" in app.expander[0].label


def test_changing_a_setting_does_not_ask_the_model_again(open_app):
    app = ask_sample(open_app("Yes [1]."))
    app.slider[0].set_value(6).run()
    assert len(app.session_state.history) == 1 and all_text(app).count("Yes [1].") == 1


def test_visitors_do_not_share_documents(open_app):
    ask_sample(open_app("Yes [1]."))
    second_visitor = open_app("Yes [1].")
    assert "pipe" not in second_visitor.session_state and not second_visitor.chat_input


def test_bad_citation_shows_a_warning(open_app):
    app = ask_sample(open_app("It is 7 [9]."))
    assert "[9]" in app.warning[0].value


def test_failure_halfway_removes_the_unchecked_text(open_app):
    app = ask_sample(open_app("The water should", LLMError("Gemini's request limit is used up")))
    assert "limit is used up" in app.error[0].value
    assert "The water should" not in all_text(app) and app.session_state.history == []


def test_daily_limit_is_shared_by_all_visitors(open_app):
    source = Path(APP).read_text().replace("MAX_QUESTIONS_PER_DAY = 100", "MAX_QUESTIONS_PER_DAY = 1")
    source = source.replace("__file__", repr(APP))
    open_app("Yes [1].")  # sets up the fake model
    first = ask_sample(AppTest.from_string(source, default_timeout=30).run())
    second = ask_sample(AppTest.from_string(source, default_timeout=30).run())
    assert not first.error
    assert "limit for today" in second.error[0].value


def test_wrong_page_range_is_explained(open_app):
    app = open_app("Yes [1].")
    app.text_input[0].set_value("ten").run()
    assert "Pages must look like" in ask_sample(app).error[0].value


def test_answer_cannot_load_an_image(open_app):
    app = ask_sample(open_app("![x](https://example.com/?q=secret) costs $5 [1]."))
    assert "![" not in all_text(app) and "\\$5" in all_text(app)


def test_streaming_gives_the_same_answer_as_waiting():
    pipe = RAGPipeline(embedder="hashing", llm="stub")
    pipe.ingest(SAMPLE)
    seen = []
    streamed = pipe.ask("How hot?", on_text=seen.append)
    assert streamed == pipe.ask("How hot?")
    assert len(seen) > 1 and seen[-1].strip() == streamed.text


def test_too_long_document_is_refused():
    with pytest.raises(ValueError, match="too long"):
        RAGPipeline(embedder="hashing", max_chunks=1).ingest(SAMPLE)


def test_damaged_pdf_is_explained(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a PDF")
    with pytest.raises(ValueError, match="damaged"):
        RAGPipeline(embedder="hashing").ingest(str(path))


def test_gemini_stream_reports_cut_off_and_empty_parts():
    from google.genai import types

    def part(text, reason=None):
        return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason=reason)])

    parts = [part("Hot "), part(None), part("water", types.FinishReason.MAX_TOKENS)]
    llm = GeminiLLM(api_key="not-a-real-key")
    llm.client = SimpleNamespace(models=SimpleNamespace(generate_content_stream=lambda **request: parts))
    replies = list(llm.stream("system", "prompt"))
    assert [r.text for r in replies] == ["Hot ", "", "water"]
    assert [r.cut_off for r in replies] == [False, False, True]


def test_ollama_stream_is_read_line_by_line(monkeypatch):
    import io
    import urllib.request

    from sherdoc.llm import OllamaLLM

    lines = b'{"response": "Hot "}\n{"response": "water", "done": true, "done_reason": "length"}\n'
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: io.BytesIO(lines))
    assert [r.text for r in OllamaLLM().stream("system", "prompt")] == ["Hot ", "water"]
    assert OllamaLLM().generate("system", "prompt") == LLMReply("Hot water", cut_off=True)


@pytest.mark.parametrize("code, reason, expected", [
    (400, "API_KEY_INVALID", "rejected the API key"),
    (400, "SOMETHING_ELSE", "refused the request"),
    (429, "RATE_LIMIT_EXCEEDED", "limit is used up"),
    (503, "UNAVAILABLE", "try again later"),
])
def test_gemini_errors_say_what_to_do(code, reason, expected):
    from google.genai import errors

    with pytest.raises(LLMError, match=expected):
        with sherdoc.llm.readable_gemini_errors():
            raise errors.APIError(code, {"error": {"message": "x", "details": [{"reason": reason}]}})


def test_badly_pasted_keys():
    assert GeminiLLM(api_key=" a-key\n").client._api_client.api_key == "a-key"
    with pytest.raises(LLMError, match="curly quote"):
        GeminiLLM(api_key="\u201ca-key\u201d")
