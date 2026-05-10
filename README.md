# DocuMind

A free, offline retrieval Q&A system over your own PDFs: upload documents, ask questions, get cited answers — no API keys required.

## What it does

- Parses uploaded PDFs page-by-page with `pypdf`.
- Chunks each page paragraph-first, falling back to sentence and hard splits with character overlap.
- Embeds chunks locally with `sentence-transformers` (`all-MiniLM-L6-v2`) — no embedding API calls.
- Persists chunks + metadata in a local ChromaDB collection on disk.
- At query time, embeds the question, retrieves the top-k most similar chunks, and renders them as a structured, cited answer. Every word in the answer comes verbatim from the documents — the system cannot hallucinate.

## Tech stack

- Python 3.11+
- FastAPI + Uvicorn (HTTP backend)
- Streamlit (chat UI, separate process)
- ChromaDB (local persisted vector store)
- sentence-transformers `all-MiniLM-L6-v2` (local CPU embeddings)
- pypdf (PDF parsing)
- pytest (tests)

**No paid APIs. No external services. Runs entirely on your machine.**

## Architecture

```
            INGEST                                  QUERY
            ------                                  -----
   PDF -> pypdf (text per page)        question -> sentence-transformers (embed)
       -> chunker (paragraph-aware)         -> ChromaDB.query(top_k)
       -> sentence-transformers (embed)     -> top-k chunks + metadata
       -> ChromaDB.add(ids, docs, meta)     -> prompts.build_extractive_answer
                                            -> answer + sources [1][2]...
```

The Streamlit UI calls the FastAPI backend over HTTP; they run as separate processes.

## How retrieval-augmented Q&A works here

- **Local embeddings.** Embedding is cheap and benefits from staying local: zero per-chunk cost, full control over the index, fast iteration on chunking strategy.
- **Extractive synthesis.** The "answer" is a structured presentation of the top retrieved chunks, each with an inline citation (document name and page). Because the answer is built from verbatim text passages, the system **cannot hallucinate** — it can only fail to find a relevant passage.
- **What gets cited.** Every retrieved chunk is rendered with a `[N]` index, source filename, and page number. The UI surfaces every cited chunk in an expandable Sources panel so you can verify the answer.
- **Optional generative mode (free, local).** If you want a synthesized prose answer instead of extracted passages, you can wire in a free local LLM such as [Ollama](https://ollama.com) running `mistral` or `llama3` and call it from `app/generate.py`. The prompt scaffolding (`build_user_prompt`, `RAG_SYSTEM_PROMPT`) is already in `app/prompts.py`.

## Setup

### Prerequisites

- Python 3.11 or newer
- Around 100 MB of disk space for the embedding model on first run (downloaded automatically by `sentence-transformers`)

### Install

```bash
cd documind
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Env file (optional)

```bash
cp .env.example .env
# then edit .env to override defaults if you want
```

All settings have sensible defaults; the `.env` file is optional.

### Run the backend

```bash
uvicorn app.api:app --reload
# -> http://localhost:8000  (auto-docs at /docs)
```

### Run the UI

In a second terminal (with the same virtualenv activated):

```bash
streamlit run app/ui.py
# -> http://localhost:8501
```

The UI reads `BACKEND_URL` from the environment (default `http://localhost:8000`).

## Usage

1. Open the Streamlit UI.
2. In the sidebar, upload a PDF and click **Ingest**. The document appears in the document list once chunking + embedding finish.
3. Type a question in the chat input.
4. Read the answer. Each cited passage shows the document name, page number, and similarity distance. The expandable **Sources** panel shows the same chunks with full metadata so you can verify.
5. Use **Remove** next to a document, or **Clear all documents**, to manage the index.

## Project structure

```
documind/
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- data/
|   |-- samples/                (your PDFs go here; see data/samples/README.md)
|   `-- chroma/                 (persisted vector store; gitignored)
|-- app/
|   |-- __init__.py
|   |-- api.py                  (FastAPI surface)
|   |-- ui.py                   (Streamlit UI)
|   |-- config.py               (pydantic-settings)
|   |-- ingest.py               (PDF -> chunks -> Chroma)
|   |-- retrieve.py             (top-k retrieval)
|   |-- generate.py             (extractive answer synthesis)
|   |-- prompts.py              (extractive + optional-LLM templates)
|   `-- chunker.py              (paragraph-aware chunker)
|-- evals/
|   |-- questions.json          (sample eval set; edit for your docs)
|   `-- run_eval.py             (eval harness)
`-- tests/
    |-- __init__.py
    |-- test_chunker.py
    |-- test_retrieve.py
    `-- test_prompt_build.py
```

## Evaluation

`evals/run_eval.py` is a lightweight smoke harness:

1. Edit `evals/questions.json`. Each entry is `{question, expected_keywords, document}`. The harness does not auto-ingest — ingest the referenced documents first via the UI or `POST /ingest`.
2. Run:
   ```bash
   python evals/run_eval.py --top-k 4
   ```
3. The script prints, per question, whether retrieval surfaced any expected keyword and whether the rendered answer contains any expected keyword, plus aggregate hit-rates.

Keyword overlap is a coarse signal — treat the harness as a smoke test, not a benchmark.

## Tests

```bash
pytest
```

`test_chunker.py` and `test_prompt_build.py` are pure-Python (no network, no model load). `test_retrieve.py` builds a small local Chroma collection with the embedding model; it skips automatically if the model can't be loaded in the current environment.

## Screenshots

Run the app and capture from Streamlit. Save to `docs/screenshots/chat.png`.

## Limitations

- **Extractive only by default.** The answer is concatenated source passages, not synthesized prose. This is a deliberate design choice that eliminates hallucination but produces longer, less natural-sounding answers than an LLM-backed system.
- **Retrieval quality depends on chunking.** Fixed-size paragraph-aware chunking is a reasonable default but suboptimal for long tables, code blocks, or heavily formatted documents.
- **Scanned PDFs need OCR.** `pypdf` extracts text from text-layer PDFs only; image-only or scanned PDFs will return empty pages.
- **Embedding model is small and general-purpose.** `all-MiniLM-L6-v2` is fast and free, but specialised domains (medical, legal, code) may retrieve poorly without a domain-tuned embedder.
- **First run downloads the embedding model** (~100 MB) into your local Hugging Face cache. Subsequent runs are offline.
- **Single-modal.** No image, table, or figure understanding — just extracted text.

## Future improvements

- Optional Ollama integration for synthesized answers (free, local LLM).
- Hybrid retrieval (BM25 + dense) with score fusion.
- Cross-encoder reranking on the top-k.
- Semantic chunking instead of fixed-size paragraph chunking.
- OCR pre-processing for scanned PDFs (e.g. `ocrmypdf`).
- Conversation memory so follow-up questions can reuse prior turns.
- More file types: DOCX, HTML, Markdown, plain text.

## License

MIT
