import os
import tempfile

import streamlit as st

from sherdoc import RAGPipeline

st.set_page_config(page_title="SherDoc", layout="wide")
st.title("SherDoc: ask your document")

with st.sidebar:
    llm = st.selectbox("LLM", ["gemini", "ollama"])
    k = st.slider("Passages to retrieve", 2, 8, 4)
    mode = st.selectbox("Retrieval", ["hybrid", "dense", "bm25"])

up = st.file_uploader("Upload a PDF, Markdown or text file", type=["pdf", "md", "txt"])
if up and st.session_state.get("file") != (up.name, llm):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, up.name)
        open(path, "wb").write(up.getbuffer())
        pipe = RAGPipeline(llm=llm)
        with st.spinner("Indexing..."):
            n = pipe.ingest(path)
    st.session_state.update(pipe=pipe, file=(up.name, llm), n=n)

if "pipe" in st.session_state:
    st.caption(f"{st.session_state.file[0]}: {st.session_state.n} chunks indexed")
    q = st.text_input("Your question")
    if q:
        ans = st.session_state.pipe.ask(q, k=k, mode=mode)
        st.markdown(ans.text)
        for problem in ans.problems:
            st.warning(problem)
        with st.expander("Passages the model read"):
            for i, c in enumerate(ans.sources, 1):
                st.markdown(f"**[{i}] {c.source}, page {c.page}**\n\n{c.text}")
