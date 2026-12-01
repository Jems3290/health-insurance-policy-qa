# Health Insurance Policy Q&A Assistant

## Model Used
- **LLM:** `gemma2:2b` running locally via Ollama (`LLM_BASE_URL` and `LLM_MODEL` are read dynamically from environment variables via Ollama's OpenAI-compatible `/v1` endpoint).
- **Embeddings:** `BAAI/bge-small-en-v1.5` running locally on CPU via `sentence-transformers`.

## Main Architectural Choices & Why
- **Direct text parsing (`corpus/text/`):** Read the pre-extracted UTF-8 text files and split on `--- page N ---` markers to preserve exact 1-indexed PDF page numbers and reliably handle `₹` and Hindi characters without heavy PDF parsing overhead.
- **Metadata extraction from filenames:** Parsed `policy` vs. `irdai` document types, policy editions (`v1`/`v2`), and UIN financial years directly from the filenames so the prompt can apply the edition and IRDAI override rules.
- **Hybrid retrieval (BM25 + Dense Embeddings):** Combined `rank-bm25` (45%) for exact insurance terms, UINs, and numbers with `BAAI/bge-small-en-v1.5` (55%) for semantic meaning, plus a lightweight filename boost for products mentioned in the query. Every query reserves 2 retrieval slots for top-matching IRDAI regulatory passages so regulatory overrides are always surfaced.
- **Numbered passage citations (`[1]`, `[2]`):** Prompted the small Gemma model to cite passage numbers rather than copying long PDF filenames, then mapped those numbers back to exact `corpus/pdf/` filenames and page numbers to eliminate citation typos and hallucinations.
- **Per-question fault tolerance:** Wrapped each question in a `try/except` block and flushed `answers.jsonl` and `trace.jsonl` line-by-line so a single failure never stops the batch.

## Performance & Resource Usage
- **Model calls per question:** 1 LLM call per question (plus 1 local CPU embedding call).
- **Average time per question:** ~114 seconds (~1.9 minutes) on CPU, including the one-time corpus indexing on startup (~11.4 minutes total for 6 practice questions).
- **Total time spent:** ~3–4 hours.

## What I Would Improve With More Time
- **Programmatic date/edition filtering:** Parse the customer's exact purchase/renewal date to hard-filter `v1` vs. `v2` editions and check IRDAI effective dates before retrieval rather than relying solely on the LLM prompt.
- **Cross-encoder reranking:** Add a lightweight CPU reranker to improve passage precision on complex multi-clause and add-on questions.
- **Index caching:** Save computed embeddings to disk keyed by a corpus hash so repeated runs skip re-embedding.

## How to Run
```powershell
pip install -r requirements.txt
$env:LLM_BASE_URL = "http://localhost:11434"
$env:LLM_MODEL = "gemma2:2b"
python run.py --corpus ./corpus --questions ./questions_practice.jsonl --out ./answers.jsonl --trace ./trace.jsonl