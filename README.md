# DocuMind

A retrieval-augmented Q&A system over your own PDFs: upload documents, ask questions, get cited answers.

## What it does

- Parses uploaded PDFs page-by-page with `pypdf`.
- Chunks each page paragraph-first, falling back to sentence and hard splits with character overlap.
- Embeds chunks locally with `sentence-transformers` (`all-MiniLM-L6-v2`) -- no embedding API calls.
- Persists chunks + metadata in a local ChromaDB collection.
- At query time, embeds the question, retrieves the top-k most similar chunks, and asks Claude to answer using only those passages -- returning the answer plus the cited source chunks.

## Tech stack

- Python 3.11+
- FastAPI + Uvicorn (HTTP backend)
- Streamlit (chat UI, separate process)
- ChromaDB (local persisted vector store)
- sentence-transformers `all-MiniLM-L6-v2` (local CPU embeddings)
- pypdf (PDF parsing)
- Anthropic Python SDK (Claude for generation)
- pytest (tests)

## Architecture

```
            INGEST                                  QUERY
            ------                                  -----
   PDF -> pypdf (text per page)        question -> sentence-transformers (embed)
       -> chunker (paragraph-aware)         -> ChromaDB.query(top_k)
       -> sentence-transformers (embed)     -> top-k chunks + metadata
       -> ChromaDB.add(ids, docs, meta)     -> prompts.build_user_prompt(question, chunks)
                                            -> Anthropic Messages API (Claude)
                                            -> answer + sources [1][2]...
```

The Streamlit UI calls the FastAPI backend over HTTP; they run as separate processes.

## How RAG works here

- **Local embeddings, hosted generation.** Embedding is cheap and benefits from staying local: no per-chunk API cost, full control over the index, fast iteration on chunking strategy. Generation needs reasoning ability, so that step calls Claude.
- **What gets cited.** Every retrieved chunk is rendered into the prompt with a `[N]` index, its source filename, and its page number. The system prompt instructs Claude to cite those numbers inline and to refuse to answer when the chunks don't contain the information. The UI surfaces every cited chunk in an expandable Sources panel so you can verify the answer.
- **Why grounding helps but does not eliminate hallucination.** The prompt is strict about "use only the sources", but the model can still misread or over-claim. Use the source panel to verify any answer that matters.

## Setup

### Prerequisites

- Python 3.11 or newer
- An Anthropic API key (`ANTHROPIC_API_KEY`)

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

### Env file

```bash
cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY
```

### Run the backend

```bash
uvicorn app.api:app --reload
# -> http://localhost:8000  (docs at /docs)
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
4. Read the answer. Expand the **Sources** section to see each cited chunk with its document name, page number, and similarity distance. If the answer cites `[2]`, that maps to the second item in the sources panel.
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
|   |-- generate.py             (Claude call)
|   |-- prompts.py              (RAG prompt templates)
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

1. Edit `evals/questions.json`. Each entry is `{question, expected_keywords, document}`. The harness does not auto-ingest -- ingest the referenced documents first via the UI or `POST /ingest`.
2. Run:
   ```bash
   python evals/run_eval.py --top-k 4
   ```
3. The script prints, per question, whether retrieval surfaced any expected keyword and whether the generated answer contains any expected keyword, plus aggregate hit-rates.

Keyword overlap is a coarse signal -- treat the harness as a smoke test, not a benchmark. Add stronger graders (LLM-as-judge, exact-answer matching, etc.) for serious evaluation.

## Tests

```bash
pytest
```

`test_chunker.py` and `test_prompt_build.py` are pure-Python (no network, no LLM). `test_retrieve.py` builds a small local Chroma collection with the embedding model; it skips automatically if the model can't be loaded in the current environment.

## Screenshots

Run the app and capture from Streamlit. Save to `docs/screenshots/chat.png`.

## Limitations

- **Hallucination is still possible** despite the strict grounding prompt. Always verify important answers against the source panel.
- **Retrieval quality depends on chunking.** Fixed-size paragraph-aware chunking is a reasonable default but suboptimal for long tables, code blocks, or heavily formatted documents.
- **Scanned PDFs need OCR.** `pypdf` extracts text from text-layer PDFs only; image-only or scanned PDFs will return empty pages.
- **Embedding model is small and general-purpose.** `all-MiniLM-L6-v2` is fast and free, but specialised domains (medical, legal, code) may retrieve poorly without a domain-tuned embedder.
- **No streaming.** The Claude response is returned in one shot.
- **Single-modal.** No image, table, or figure understanding -- just extracted text.
- **No fine-tuning.** The model is used zero-shot.

## Future improvements

- Hybrid retrieval (BM25 + dense) with score fusion.
- Cross-encoder reranking on the top-k.
- Semantic chunking instead of fixed-size paragraph chunking.
- Streaming responses end-to-end (Claude streaming -> FastAPI SSE -> Streamlit).
- OCR pre-processing for scanned PDFs (e.g. `ocrmypdf`).
- Conversation memory so follow-up questions can reuse prior turns.
- More file types: DOCX, HTML, Markdown, plain text.

## License

MIT
