# SherDoc

*Elementary answers from your documents, with citations.*

**[Live demo](https://sherdoc.streamlit.app/)** (it sleeps when unused, so the first visit can be slow; please don't upload private documents)

![SherDoc web app: a question about the NIST PDF answered with citations [1] and [2], and an off-topic question answered with "I don't know based on the provided document."](docs/demo.png)

*The live demo with Gemini, searching the 48-page NIST AI RMF PDF: one answer with citations, and one refusal because the document does not hold the answer.*

Ask questions about a document you give it (PDF, Markdown or TXT) and get answers that cite the exact passages they came from.

## How it works

```
document -> pages -> overlap-aware chunks -> embeddings, text and metadata saved in Chroma
         -> BM25 index rebuilt from the saved text at each start
question -> file and page filter -> dense search + BM25 search -> Reciprocal Rank Fusion -> top-k passages
         -> prompt (answer only from context, cite [n], say "I don't know" otherwise) -> LLM
         -> answer streamed to the web page as it is written
         -> check refusal, citation numbers and cut-off -> cited answer, with warnings if a check fails
```

- **Chunking:** recursive splitting (paragraph, line, sentence, word) with overlap, keeping source and page numbers.
- **Hybrid retrieval:** vector similarity (local sentence-transformers embeddings) plus BM25 keyword search, merged with RRF.
- **Saved index:** in the terminal app, Chroma keeps the index on disk, so an unchanged file is not embedded again. An edited file replaces its old version.
- **Metadata filter:** search only some files or pages.
- **Grounded generation:** the prompt tells the model to use only the retrieved passages, cite them, and reply with one fixed "I don't know" sentence when they hold no answer.
- **Answer checks:** code warns when an answer cites nothing, cites a passage that does not exist, or was cut off.
- **Context-window check:** if the prompt might not fit, the lowest-ranked passages are left out and the user is told.
- **Swappable LLM:** Gemini (default, `gemini-3.5-flash-lite`), Ollama (local, `llama3.2`) or a stub for tests. Change the model with `--model` and the answer limit with `--max-tokens` (default 1024). `--temperature` (default 0.1) works with Ollama only. Retrieval needs no API key.
- **Web app:** upload a document, watch the answer arrive, and open the passages behind it. Each visitor's index is separate and stays in memory.
- **Evaluation:** `sherdoc.evaluate` measures retrieval (hit@k, MRR) and `sherdoc.answer_eval` measures the answers (faithfulness with an LLM judge, refusals, prompt and temperature comparisons).

## Run it

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...            # free key from Google AI Studio

python -m sherdoc.cli path/to/file.pdf          # terminal Q&A; saves the index in .sherdoc_index/
python -m sherdoc.cli path/to/file.pdf --pages 10-20   # search only these pages
python -m sherdoc.cli                          # search every file saved so far
streamlit run app.py                           # web app, opens in your browser
python -m pytest                               # tests
python -m sherdoc.evaluate --doc sample_docs/coffee_guide.md --eval sample_docs/coffee_eval.json -k 1 --chunk-size 250
```

Use Ollama instead of Gemini with `--llm ollama` (needs `ollama serve` and a pulled model).

## Web app and deployment

- **Private by visitor.** An uploaded file is indexed in memory for that visit only. A temporary copy is deleted as soon as it has been read. Refreshing the page loses the document. The saved Chroma index is used only by the terminal app, because one shared index could show a visitor's file to someone else.
- **One embedding model for everyone.** It is the largest thing in memory and holds no visitor data. With it loaded and the 48-page NIST PDF indexed, the app used about 1.1 GB (one visitor, one run on Linux). Streamlit Community Cloud allows [about 2.7 GB at most](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).
- **Answers are streamed, then checked.** Warnings can only appear once the answer is complete. If the model fails halfway, the unfinished text is removed.
- **Limits:** files up to 10 MB and 1500 chunks, and 100 Gemini questions a day for all visitors together (`MAX_QUESTIONS_PER_DAY` in `app.py`). The count is in memory, so a restart sets it back to 0.

To deploy on Streamlit Community Cloud (free):

1. Create a new key in [Google AI Studio](https://aistudio.google.com/apikey), used only for the demo, in a project without billing.
2. On [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click **Create app**, and choose this repository, branch `main` and file `app.py`.
3. Under **Advanced settings**, choose Python 3.13 and put this in **Secrets**: `GEMINI_API_KEY = "your-key"`. Never put the key in the repository.
4. Click **Deploy**.

How it was tested: automated tests run `app.py` with a fake model. It was also run in Chromium with the real embedding model, the NIST PDF and a fake local Gemini server. On the deployed app, with the real Gemini, the project author asked the two questions listed under [Generation](#generation): one was answered with citations and the other was refused, both correctly.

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

## Saved index and metadata filter

Same document, 20 questions, embedding model and chunk settings as above. The second document is a similar one: NIST, *Generative AI Profile*, [NIST AI 600-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf), July 2024.

| Index | Chunks | dense hit@4 | bm25 hit@4 | hybrid hit@4 | hybrid MRR@8 |
|---|---|---|---|---|---|
| in memory | 178 | 17/20 | 18/20 | 19/20 | 0.81 |
| Chroma, read back from disk | 178 | 17/20 | 18/20 | 19/20 | 0.81 |
| Chroma, both documents, no filter | 447 | 15/20 | 16/20 | 17/20 | 0.75 |
| Chroma, both documents, filtered to the right file | 447 | 17/20 | 17/20 | 19/20 | 0.80 |

- **Chroma changed no result here.** In all three search modes, all 20 questions got the same top 8 chunks in the same order. Chroma's index (HNSW) is approximate, so this may not hold for much larger collections.
- **The second start skips embedding, but for one PDF the gain is small.** Indexing took 2.4 s the first time and 0.03 s the second (one run, 4 CPU cores, no GPU). A whole terminal run only went from about 9 s to 7 s, because most of it is loading the embedding model, which still happens every time. The gain grows with the number of pages.
- **A similar document gets in the way, and the filter mostly fixes it.** Without the filter, hybrid lost 2 of its 19 hits. With it, both came back.
- **The filter does not fully isolate BM25.** BM25 weighs a word by how rare it is across every saved file, so another file still shifts its scores. That cost it one question.

```bash
python -m sherdoc.persistence_experiment --doc NIST.AI.100-1.pdf --other NIST.AI.600-1.pdf --eval eval/nist_ai_rmf_questions.json
```

## Generation

- **Temperature does nothing on Gemini.** Google's documentation says [Gemini 3.5 Flash-Lite and later ignore it](https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.6), so SherDoc does not send it. Ollama does use it.
- **Token counts are estimated**, at 3 characters per token. Over the 178 chunks of the NIST PDF, English text averaged 4.8 characters per token with the Qwen2.5 tokenizer, so the estimate is normally high, which is the safe direction. One chunk, on a table-of-contents page, was underestimated (265 against 293). Text in other languages could be too.
- **Max tokens includes Gemini's thinking tokens**, so a low limit can cut off an answer or leave it empty.

A first check, not an evaluation: 8 questions on the NIST PDF, each asked once, with Llama 3.2 3B (4-bit, in Ollama), hybrid search, k=4 and temperature 0.1.

| Question type | Count | Result |
|---|---|---|
| Answer is in the retrieved passages | 4 | 4 answered, each citing passage 1; an AI assistant compared them with the document text and found them correct |
| Answer is in the document but retrieval misses it | 1 | refused |
| Answer is not in the document | 3 | 3 refused |

The refusal on the missed question is a retrieval failure: the document has the answer, but the model never saw it.

With Gemini, only two live questions have been tried, by the project author, once in the terminal app and once on the deployed web app: "What is residual risk?" was answered both times with the definitions on PDF pages 13 and 37, and "Who won the 2022 FIFA World Cup?" was refused. How SherDoc handles cut-off and blocked Gemini replies was only checked against a fake local server.

## Answer evaluation

Same document, hybrid search, k=4. Answers came from Llama 3.2 3B, and a different, larger model (Qwen2.5 7B) judged them. Both ran in Ollama, 4-bit. **These numbers describe Llama 3.2, not Gemini**, which has not been evaluated.

Questions: the 20 above, plus 15 the document does not answer (`eval/nist_ai_rmf_unanswerable.json`). Of those, 12 are close to its topic, such as "How much does it cost to implement the AI RMF?".

### Prompts (temperature 0, each question asked once)

| Prompt | Answered (document has it) | Refused (document lacks it) | Faithful, of those answered |
|---|---|---|---|
| basic: no refusal rule | 20/20 | 0/15 | 15/20 (1 more had no verdict) |
| **current** | 19/20 | 15/15 | 19/19 |
| strict: extra warnings | 19/20 | 15/15 | 18/19 |

"Refused" means the exact "I don't know" sentence. "Faithful" means the judge found every claim in the passages the model was given. It does not check that the answer is complete, or that each citation number is the right one.

- **The refusal rule matters.** Without it, 13 of the 15 replies did say in their own words that the passages lack the answer. The other two added facts from outside the document: made-up EU AI Act risk levels, and publication dates for the Cybersecurity Framework.
- **The strict prompt did not help**, so the current one stays. One of its answers ended with "I don't know" after answering.
- **The one false refusal is a retrieval failure.** It is the question that every search mode misses at k=4 (see above), so the model never saw the answer.

### Temperature (current prompt, every second question, 3 runs each)

| Temperature | Answered (document has it) | Refused (document lacks it) | Faithful, of those answered | Answers with a warning | Questions whose wording changed |
|---|---|---|---|---|---|
| 0 | 30/30 | 24/24 | 30/30 | 0/54 | 2/18 |
| 1.0 | 30/30 | 21/24 | 29/30 | 5/54 | 12/18 |

These are 18 questions asked three times, not 54 separate ones. At 1.0 the model sometimes cited a passage [5] that does not exist, left out citations, or added text to a refusal. None of the three missed refusals invented an answer. Temperature 0 was not perfectly repeatable either. The default, 0.1, was not tested.

### How far to trust the judge

- On 20 hand-written answers with known verdicts it got **20/20** (10 right, 10 with one planted error). Those errors were fairly obvious.
- It is **wrong about honest "not in the passages" replies**: it rejected 3 of 3 in a follow-up check (the last four examples in `eval/judge_check.json`). That lowers the basic prompt's score on at least one question.
- An AI assistant read the answers too. It found an error the judge missed: at temperature 1.0 one answer said "resilient" where the document says "secure". It also found rejections that looked wrong, including the strict prompt's only one. Read the table as approximate.
- Everything comes from one document, and an AI assistant wrote the questions and judge examples. The current prompt was not tuned on them, but 35 questions is a small test, and a difference of one or two means nothing.

### What changed because of this

- SherDoc now warns when an answer also contains the refusal sentence. This was added after the runs, so the warning counts above do not include it.
- Known and not fixed: Llama sometimes writes a page number next to a citation, and 4 of 104 were wrong. Trust the page in the passage list, which comes from the code.

All answers and verdicts are in `eval/results/`. To run it (needs `ollama serve`; repeat a command to continue an interrupted run, or add `--out my_results` to start fresh):

```bash
ollama pull llama3.2
ollama pull qwen2.5:7b
python -m sherdoc.answer_eval judge --doc NIST.AI.100-1.pdf
python -m sherdoc.answer_eval prompts --doc NIST.AI.100-1.pdf --out my_results
python -m sherdoc.answer_eval temperature --every 2 --doc NIST.AI.100-1.pdf --out my_results
```

## Limits

- The citation check proves that a cited passage exists, not that it supports the sentence. Faithfulness is measured only in the evaluation, not checked while you use the app. A document with its own numbered references, such as [2], could also confuse it.
- The prompt tells the model to ignore instructions inside documents. That lowers the risk of prompt injection but does not remove it.
- On Gemini's free tier, Google [uses your data to improve its products](https://ai.google.dev/gemini-api/docs/pricing?hl=en). Use Ollama for private documents.
- Scanned PDFs (images) are not supported; there is no OCR.
- The web app forgets the document when the page is refreshed, and answers each question without the earlier ones. The free host puts it to sleep after 12 hours without visitors, so the first visit after that is slow.
- One visitor can use up the web app's whole daily question limit, because there are no logins.
- `.sherdoc_index/` holds the text of your documents, unencrypted. Delete the folder to remove them, or use `--no-save`.
- Files are told apart by name, so two different files with the same name replace each other in the saved index.
- After changing the chunking or loading code, delete `.sherdoc_index/`. SherDoc notices changed files and settings, not changed code.
- No reranker yet. The coffee sample only shows that the evaluation runs; the experiments above use one document and 20 questions, so measure on your own documents.
