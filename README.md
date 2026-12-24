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
A question counts as a hit if a retrieved passage contains `answer_snippet`. Only letters and digits are compared, because PDF text has line breaks and end-of-line hyphens.

## Chunk size and overlap experiment

Document: NIST, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*, [NIST AI 100-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf), January 2023 (48 PDF pages). Download it yourself; it is not stored in this repo.

Questions: 20 in `eval/nist_ai_rmf_questions.json`, drafted with an AI assistant. Each has the exact phrase that answers it. `page` is the PDF page, not the printed page number.

| Chunk size | Overlap | Chunks | hit@4 | MRR@4 | Hit in 3200 chars | Answers cut |
|---|---|---|---|---|---|---|
| 200 | 0 | 645 | 9/20 | 0.42 | 9/20 | 10 |
| 200 | 30 | 943 | 6/20 | 0.24 | 8/20 | 10 |
| 200 | 60 | 1090 | 7/20 | 0.27 | 12/20 | 6 |
| 400 | 0 | 314 | 18/20 | 0.78 | 18/20 | 2 |
| 400 | 60 | 367 | 14/20 | 0.56 | 15/20 | 4 |
| 400 | 120 | 420 | 17/20 | 0.79 | 18/20 | 1 |
| 800 | 0 | 162 | 19/20 | 0.76 | 19/20 | 0 |
| **800** | **120** | 178 | 19/20 | 0.81 | 19/20 | 0 |
| 800 | 240 | 205 | 18/20 | 0.76 | 18/20 | 0 |
| 1600 | 0 | 88 | 18/20 | 0.84 | 17/20 | 0 |
| 1600 | 240 | 97 | 19/20 | 0.92 | 18/20 | 0 |
| 1600 | 480 | 106 | 18/20 | 0.78 | 18/20 | 0 |

How it was measured: hybrid search with all-MiniLM-L6-v2 embeddings. The `sentence-transformers` version of the model and its ONNX copy gave the same table. "Hit in 3200 chars" gives every setting the same amount of retrieved text, because four large chunks hold more text than four small ones. "Answers cut" counts phrases that no single chunk holds in full.

What we learned:

- **200 characters is too small.** Half the answers were cut in two at overlap 0.
- **A small overlap can hurt.** The PDF text splits into lines, and overlap uses up room in the chunk. At size 200, overlap 30 often left room for one new line instead of two, so there were more chunks and more cuts to go wrong.
- **800 with overlap 120 stays the default.** It cut no answers and found 19 of 20, but overlap 0 also found 19 of 20, so this test does not show that overlap helps at 800.
- **1600 is not clearly better.** With overlap 0, 52 of its 88 chunks are longer than the 256 word pieces the embedding model reads, so the end of those chunks is ignored by dense search.
- **20 questions is a small test.** One question is 5 percentage points, so differences of one or two questions are not meaningful.

Run it (add `--mode dense` or `--mode bm25` to test one search type):

```bash
python -m sherdoc.chunk_experiment --doc NIST.AI.100-1.pdf --eval eval/nist_ai_rmf_questions.json
```

## Retrieval comparison

Same document, 20 questions and embedding model as above, with 800-character chunks and overlap 120 (178 chunks). The ONNX copy of the model gave the same table here too.

| Search | hit@1 | hit@2 | hit@4 | hit@8 | MRR@8 |
|---|---|---|---|---|---|
| dense | 11/20 | 13/20 | 17/20 | 19/20 | 0.68 |
| bm25 | 12/20 | 14/20 | 18/20 | 19/20 | 0.72 |
| **hybrid** | 14/20 | 17/20 | 19/20 | 19/20 | 0.81 |

hit@k is the number of questions whose answer phrase is in the top k chunks. MRR averages 1/position of the first chunk that has it, so it rewards ranking the answer higher.

What we learned:

- **Hybrid stays the default, but its lead is small.** At k=4 it found one more answer than BM25 and two more than dense. With 20 questions that is not proof that it is better in general.
- **Hybrid can also hurt.** For "Which safety risks need to be handled first?" dense ranked the answer 1st and BM25 left it out of its top 8, so hybrid put it 3rd.
- **Hybrid needs two decent searches.** With the word-hashing embedder used in tests (`--embedder hashing`) in place of the real model, dense fell to 10/20 at k=4 and pulled hybrid down to 15/20, below BM25 alone at 18/20.
- **One question fails in every mode at k=4:** "When should an organization stop developing or deploying an AI system?" The document says development "should cease in a safe manner", inside a passage mostly about prioritising risks. BM25 ranked it 8th; dense and hybrid left it out of their top 8.
- **k stays at 4.** For hybrid, k=8 found no more answers and sends about twice as much text to the LLM.
- **Tried and not kept:** removing common words ("the", "should") from BM25. Hybrid hit@4 did not improve (18/20 or 19/20, depending on the word list). This was a one-off trial and its code is not in the repo.

The questions were written by an AI assistant that had read the document, so they may share more words with it than real questions would. That would favour BM25.

```bash
python -m sherdoc.retrieval_experiment --doc NIST.AI.100-1.pdf --eval eval/nist_ai_rmf_questions.json
```

## Limits

- Scanned PDFs (images) are not supported; there is no OCR.
- The index lives in memory and is rebuilt on each run.
- No reranker yet. The coffee sample only shows that the evaluation runs; the experiments above use one document and 20 questions, so measure on your own documents.
