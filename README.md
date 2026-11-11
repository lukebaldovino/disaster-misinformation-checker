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

   All PDF, OCR, and HTML evidence passes through the shared deterministic
   preprocessing pipeline before chunking and embedding. Vectors include
   `source_id`, `pipeline_version`, and `text_cleaned` metadata so cleaning
   changes can be identified and migrated without broad namespace deletion.

Each indexed chunk includes citation metadata extracted from the report:
the bulletin title, issued date, official URL printed in the PDF, filename,
and page number. Re-run the indexing command after adding this metadata logic
to refresh existing vectors before checking claims.

The command does not delete existing Pinecone records. Each vector ID includes
the source filename, page, and chunk number, so adding another document keeps
chunks from earlier sources available. Running the command again refreshes records with
matching IDs while leaving records from other sources untouched.

To reprocess one source with explicit legacy vector IDs, use the migration
command. It upserts and verifies the cleaned replacement before deleting only
the supplied old IDs; use `--dry-run` to inspect the replacement without
writing Pinecone. Ambiguous legacy IDs must be held for manual mapping rather
than deleted by namespace.

```powershell
uv run python -m backend.app.rag.migrate_index `
  "data\raw\PAGASA\TCB\TCB#9_maymay.pdf" `
  --old-vector-id "TCB#9_maymay.pdf:1:0" `
  --dry-run
```

## Add official HTML advisories

Maintain manually approved official URLs in [`data/sources.json`](data/sources.json).
The initial registry contains PHIVOLCS earthquake, volcano, and tsunami sources.
Index them with:

```powershell
uv run python -m backend.app.rag.index_html
```

HTML ingestion checks `robots.txt`, uses a bounded request timeout, rejects
non-HTML responses, removes navigation and unrelated page elements, and refuses
pages where reliable advisory content cannot be identified. Use
`--skip-robots` only for local testing. The extractor preserves headings, lists,
dates, warning levels, locations, and units, then sends chunks through the same
MiniLM embedding model and Pinecone `reports` namespace used by PDFs.

HTTPS verification uses the bundled CA certificates by default. If your network
uses a custom certificate authority, set `TAMARAW_CA_BUNDLE` to its PEM file.
For local troubleshooting only, you can use `--insecure`; do not use that mode
for normal ingestion because it disables protection against certificate
spoofing:

```powershell
uv run python -m backend.app.rag.index_html --insecure
```

HTML versions are tracked in `data/document-registry.json` (created on first
successful indexing). SHA-256 content hashes prevent re-indexing unchanged
pages, while changed pages receive new deterministic vector IDs so historical
advisories remain available. An advisory is marked current only when an explicit
source status, update, or cancellation signal supports that conclusion; unknown
status is not guessed.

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
