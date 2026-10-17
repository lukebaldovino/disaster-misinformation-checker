# Disaster Misinformation Checker

## Add reports to the knowledge base

1. Copy each trusted disaster or weather report PDF into
   [`data/raw`](data/raw).
2. From the repository root, run:

   ```powershell
   uv run python -m backend.app.rag.index_pdfs
   ```

   To use another folder, pass `--data-dir C:\path\to\pdfs`.
3. The command extracts and embeds every PDF, then upserts the vectors into
   the configured Pinecone index and `reports` namespace.

Each indexed chunk includes citation metadata extracted from the report:
the bulletin title, issued date, official URL printed in the PDF, filename,
and page number. Re-run the indexing command after adding this metadata logic
to refresh existing vectors before checking claims.

The command does not delete existing Pinecone records. Each vector ID includes
the PDF filename, page, and chunk number, so adding another PDF keeps chunks
from earlier PDFs available. Running the command again refreshes records with
matching IDs while leaving records from other sources untouched.

Set `PINECONE_API_KEY` in the environment before indexing. Use `uv run` (or
`.venv\Scripts\python.exe` on Windows) so the project's dependencies,
including `pypdf`, are available. The existing
defaults use the `sentence-transformers/all-MiniLM-L6-v2` embedding model and
the `disaster-report-chunks` index.
