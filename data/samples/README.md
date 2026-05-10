# Sample PDFs

This folder is intentionally empty of PDFs. To use DocuMind, drop your own PDF files here (or upload them via the Streamlit UI).

## How to add documents

Option A — via the UI:
1. Run the backend and the Streamlit UI (see the project root README).
2. Use the upload widget in the sidebar to add a PDF.

Option B — via the API:
```bash
curl -F "file=@/path/to/your.pdf" http://localhost:8000/ingest
```

Option C — drop here and ingest manually:
1. Copy your PDF into `data/samples/`.
2. Use the API or UI to ingest it (the file is not auto-ingested).

## Suggestions for things to try

- Public domain books from Project Gutenberg (PDF versions)
- Open-access research papers from arXiv
- Public technical documentation PDFs
- Your own notes, lecture slides, or course readings

PDFs are git-ignored so anything you drop here stays local.
