# SherDoc

*Elementary answers from your documents, with citations.*

Ask questions about a document you give it (PDF, Markdown or TXT) and get answers that cite the exact passages they came from.

## How it works

```
document -> pages -> overlap-aware chunks -> embeddings + BM25 index
question -> dense search + BM25 search -> Reciprocal Rank Fusion -> top-k passages
         -> prompt (answer only from context, cite [n], say "I don't know" otherwise) -> LLM -> cited answer
```

- **Chunking:** recursive splitting (paragraph, line, sentence, word) with overlap, keeping source and page numbers.
- **Hybrid retrieval:** vector similarity (local sentence-transformers embeddings) plus BM25 keyword search, merged with RRF.
- **Grounded generation:** the prompt restricts the model to the retrieved passages and requires citations.
- **Swappable LLM:** Gemini (default), Ollama (local) or a stub for tests, with `--temperature` (default 0.1) and `--max-tokens` options. Retrieval needs no API key.
- **Evaluation:** `sherdoc.evaluate` compares dense, BM25 and hybrid retrieval (hit@k, MRR) on your own question set.

## Run it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...            # free key from Google AI Studio

python -m sherdoc.cli path/to/file.pdf          # terminal Q&A
streamlit run app.py                           # web UI with upload
python -m pytest                               # tests
python -m sherdoc.evaluate --doc sample_docs/coffee_guide.md --eval sample_docs/coffee_eval.json -k 1 --chunk-size 250
```

Use Ollama instead of Gemini with `--llm ollama` (needs `ollama serve` and a pulled model).

## Evaluation file format

```json
[{"question": "What temperature should the water be?", "answer_snippet": "between 92 and 96 degrees"}]
```
A question counts as a hit if a retrieved passage contains `answer_snippet`.

## Limits

- Scanned PDFs (images) are not supported; there is no OCR.
- The index lives in memory and is rebuilt on each run.
- No reranker yet; the sample evaluation set is small and only shows the harness works. Measure on your own documents.
