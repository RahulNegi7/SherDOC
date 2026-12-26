"""Web page for SherDoc. Run it with: streamlit run app.py

Streamlit runs this whole file again after every click. Anything that must survive goes in
st.session_state (one visitor) or st.cache_resource (shared by every visitor).
"""
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from sherdoc.answer_checks import cited_numbers
from sherdoc.embeddings import get_embedder
from sherdoc.filters import SearchFilter, parse_pages
from sherdoc.llm import LLMError, ollama_is_running
from sherdoc.pipeline import RAGPipeline

SAMPLE = Path(__file__).parent / "sample_docs" / "coffee_guide.md"
MAX_CHUNKS = 1500  # several hundred PDF pages; more would keep the shared CPU busy for too long
MAX_QUESTIONS_PER_DAY = 100  # Gemini questions, all visitors together, because they share one API key


@st.cache_resource(show_spinner="Loading the embedding model...")
def shared_embedder():
    """One copy for everyone. The model is the largest thing in memory and holds no visitor data."""
    return get_embedder("sentence-transformers")


class DailyLimit:
    """Counts questions from all visitors. The count is in memory, so a restart sets it back to 0."""

    def __init__(self, limit: int):
        self.limit, self.used, self.day = limit, 0, None
        self.lock = threading.Lock()  # Streamlit runs each visitor in a separate thread

    def take_one(self) -> bool:
        """Use up one question. False if none are left today (UTC)."""
        with self.lock:
            today = datetime.now(timezone.utc).date()
            if today != self.day:
                self.day, self.used = today, 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


@st.cache_resource
def daily_limit() -> DailyLimit:
    return DailyLimit(MAX_QUESTIONS_PER_DAY)


def index_document(name: str, data: bytes) -> None:
    """Index a document for this visitor only."""
    pipe = RAGPipeline(embedder=shared_embedder(), max_chunks=MAX_CHUNKS)  # no index_dir: memory only
    with tempfile.TemporaryDirectory() as folder:  # the loader needs a file; deleted when this block ends
        path = Path(folder) / Path(name).name
        path.write_bytes(data)
        pipe.ingest(str(path))
    st.session_state.update(pipe=pipe, doc_name=name, history=[])


def safe_markdown(text: str) -> str:
    """Keep **bold** and lists, but show $ as a dollar sign, not maths. Also block images: a
    document could trick the model into writing one whose web address leaks the text."""
    return text.replace("$", "\\$").replace("![", "!\\[")


def show_answer(answer) -> None:
    """Warnings and passages. The answer text is already on the page, because it was streamed."""
    for problem in answer.problems:
        st.warning(problem)
    cited = cited_numbers(answer.text)
    if answer.sources:
        with st.expander(f"Passages the model read ({len(answer.sources)})"):
            for number, chunk in enumerate(answer.sources, 1):
                label = " (cited)" if number in cited else ""
                st.markdown(f"**[{number}] page {chunk.page}**{label}")
                st.text(chunk.text)  # plain text, so the passage looks exactly as the model saw it


def ask(question: str, k: int, mode: str, search_filter: SearchFilter | None) -> None:
    pipe = st.session_state.pipe
    if pipe.llm_name == "gemini" and not daily_limit().take_one():
        st.error("This demo has reached its question limit for today. Please come back tomorrow.")
        return
    box = st.empty()  # rewritten each time more of the answer arrives
    box.markdown("Searching the document...")
    try:
        answer = pipe.ask(question, k=k, mode=mode, search_filter=search_filter,
                          on_text=lambda text: box.markdown(safe_markdown(text)))
    except (LLMError, ValueError) as e:
        box.empty()  # half an answer has not been checked, so don't leave it on the page
        st.error(str(e))
        return
    box.markdown(safe_markdown(answer.text))
    show_answer(answer)
    st.session_state.history.append((question, answer))


st.set_page_config(page_title="SherDoc", page_icon="🔎")
st.title("SherDoc")
st.caption("Elementary answers from your documents, with citations.")

with st.sidebar:
    # Ollama runs on your own computer, so the public demo does not offer it.
    llm = st.selectbox("LLM", ["gemini", "ollama"] if ollama_is_running() else ["gemini"])
    mode = st.selectbox("Search", ["hybrid", "dense", "bm25"])
    k = st.slider("Passages to retrieve", 2, 8, 4)
    pages = st.text_input("Only these pages (optional)", placeholder="13 or 10-20")

upload = st.file_uploader("Upload a PDF, Markdown or text file", type=["pdf", "md", "txt"])
st.caption("Your file is searched in this app's memory, is not saved, and is not shown to other visitors. "
           "With Gemini, your questions and the passages found are sent to Google, which may use them "
           "to improve its products. Please don't upload private documents.")
use_sample = st.button("Or try the sample coffee guide")

try:
    # file_id changes with every upload, so a new file with an old name is still indexed.
    if upload and st.session_state.get("file_id") != upload.file_id:
        st.session_state.file_id = upload.file_id
        st.session_state.pop("pipe", None)  # if this file fails, don't keep answering from the old one
        with st.spinner("Indexing..."):
            index_document(upload.name, upload.getvalue())
    elif use_sample:
        index_document(SAMPLE.name, SAMPLE.read_bytes())
except ValueError as e:
    st.error(str(e))

if "pipe" not in st.session_state:
    st.stop()

pipe = st.session_state.pipe
pipe.use_llm(llm)
st.success(f"Ready: {st.session_state.doc_name} ({len(pipe.chunks)} chunks). "
           "Each question is answered on its own, without the earlier ones.")

for old_question, old_answer in st.session_state.history:
    st.chat_message("user").text(old_question)
    with st.chat_message("assistant"):
        st.markdown(safe_markdown(old_answer.text))
        show_answer(old_answer)

question = st.chat_input("Ask about the document", max_chars=500)
if question:
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        try:
            search_filter = SearchFilter(None, *parse_pages(pages)) if pages.strip() else None
        except ValueError as e:
            st.error(str(e))
        else:
            ask(question, k, mode, search_filter)
