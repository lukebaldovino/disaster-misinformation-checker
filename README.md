# Disaster Misinformation Checker

## Add reports to the knowledge base

1. Copy each trusted disaster or weather report PDF or image (`.png`, `.jpg`,
   `.jpeg`, `.tif`, or `.tiff`) into
   [`data/raw`](data/raw).
   Text PDFs use their embedded text. Scanned or image-only PDF pages and
   standalone images are processed with local Tesseract OCR.
2. From the repository root, run:

   ```powershell
   uv run python -m backend.app.rag.index_pdfs
   ```

   To ingest another folder, pass `--data-dir C:\path\to\pdfs`. To ingest only
   one file, pass the file path directly:

   ```powershell
   uv run python -m backend.app.rag.index_pdfs `
     --data-dir "C:\path\to\one-report.pdf"
   ```
3. The command extracts/OCRs and embeds every supported document, then upserts the vectors into
   the configured Pinecone index and `reports` namespace.

Each indexed chunk includes citation metadata extracted from the report:
the bulletin title, issued date, official URL printed in the PDF, filename,
and page number. Re-run the indexing command after adding this metadata logic
to refresh existing vectors before checking claims.

The command does not delete existing Pinecone records. Each vector ID includes
the source filename, page, and chunk number, so adding another document keeps
chunks from earlier sources available. Running the command again refreshes records with
matching IDs while leaving records from other sources untouched.

Set `PINECONE_API_KEY` in the environment before indexing. Use `uv run` (or
`.venv\Scripts\python.exe` on Windows) so the project's dependencies,
including `pypdf`, are available. The existing
defaults use the `sentence-transformers/all-MiniLM-L6-v2` embedding model and
the `disaster-report-chunks` index.

## OCR setup

The Python package `pytesseract` calls the Tesseract executable, which must also
be installed on the machine. On Windows, install Tesseract and either add its
install directory to `PATH` or set the `TESSERACT_CMD` environment variable to
the executable path. If OCR is required and Tesseract cannot run, indexing
fails explicitly instead of adding incomplete evidence.
