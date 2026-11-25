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

## Automated source worker

The standalone worker monitors official sources independently of FastAPI. The
PAGASA and PHIVOLCS adapters are reusable source implementations. Manual
one-source commands remain available for diagnostics:

```powershell
uv run python -m backend.app.worker.worker --source PAGASA
uv run python -m backend.app.worker.worker --source PAGASA --dry-run
uv run python -m backend.app.worker.worker --source PHIVOLCS --dry-run
uv run python -m backend.app.worker.scheduler
```

If this machine cannot validate WOVOdat's certificate chain, use an explicit
corporate or local CA PEM bundle:

```powershell
uv run python -m backend.app.worker.worker --source PHIVOLCS --dry-run `
  --ca-bundle "C:\path\to\ca-bundle.pem"
```

Only for local troubleshooting, TLS verification can be disabled:

```powershell
$env:TAMARAW_INSECURE_TLS="1"
uv run python -m backend.app.worker.worker --source PHIVOLCS --dry-run
```

PAGASA monitoring uses the official daily forecast PDF at
`https://pubfiles.pagasa.dost.gov.ph/tamss/weather/pf.pdf`. The scheduler
checks it every **12 hours** in `Asia/Manila`. Unchanged SHA-256 content is
skipped; changed content creates a new indexed version. A failed download
leaves the previous active version in place.

PHIVOLCS WOVOdat bulletins are discovered from the official listing at
`https://wovodat.phivolcs.dost.gov.ph/bulletin/list-of-bulletin`. The adapter
parses server-rendered English bulletin links, including the bulletin ID,
volcano route/name, bulletin date, language, and canonical detail URL. The
initial implementation indexes English HTML entries only; Filipino variants
are not indexed as separate duplicates.

The FastAPI lifespan starts both PAGASA and PHIVOLCS in the existing shared
APScheduler instance. Each source performs an immediate startup check, then
recurs every 12 hours for PAGASA and every hour for PHIVOLCS. Configure intervals
with `TAMARAW_PAGASA_INTERVAL_SECONDS` and
`TAMARAW_PHIVOLCS_INTERVAL_SECONDS`. The normal local startup is still:

```powershell
$env:PINECONE_API_KEY="your-pinecone-key"
uv run uvicorn main:app --app-dir backend/app --reload
```

### Start the frontend locally

Serve the `frontend` directory through a local HTTP server rather than opening
`index.html` directly. For example, VS Code Live Server can serve it at
`http://127.0.0.1:5500`; the frontend then calls the FastAPI endpoint at
`http://127.0.0.1:8000/api/check`.

FastAPI allows `http://127.0.0.1:5500` and `http://localhost:5500` by default.
Set `TAMARAW_CORS_ORIGINS` to a comma-separated list when using another
frontend origin:

```powershell
$env:TAMARAW_CORS_ORIGINS="http://127.0.0.1:5500,http://localhost:5500"
```
to run frontend:
```powershell
cd frontend
uv run python -m http.server 5500
```
to run backend:
```powershell
$env:PINECONE_API_KEY="your-pinecone-key"
$env:GEMINI_API_KEY="your-gemini-key"

uv run uvicorn main:app --app-dir backend/app --reload
```
The frontend does not contain Pinecone, Gemini, or other backend credentials.
To use another API host during local development, set
`window.TAMARAW_API_BASE_URL` before loading `app.js`.

### Live web evidence for claim checks

Set `TAVILY_API_KEY` in the repository-root `.env` file to enable Tavily Search.
Use [`.env.example`](.env.example) as a template; never commit `.env` or put
the key in frontend code. The key is read by the backend only.

Each `/api/check` request runs the Tavily basic search (up to five results) in
parallel with Pinecone retrieval. Searches are localized to the Philippines and
prefer PAGASA, PHIVOLCS, NDRRMC, OCD, DOST, and government domains without
excluding reputable news or other sources. Only Tavily's search-result content
is used; pages are not crawled, and live results are not added to Pinecone or
the document registry.

Live results are marked separately from indexed evidence in the response.
Tavily failures, including a missing or invalid key, do not block Pinecone
evidence; Pinecone failures do not block live evidence. If neither source
provides usable evidence, the endpoint returns `INSUFFICIENT_EVIDENCE`.

Startup jobs and recurring jobs use separate stable IDs, `replace_existing`,
`max_instances=1`, and source-specific SQLite locks. This prevents duplicate
reload/startup execution and keeps PAGASA/PHIVOLCS failures independent.
APScheduler shuts down with the FastAPI lifespan.

The worker records discovery runs, document outcomes, content hashes, versions,
and exact Pinecone vector IDs in `data\raw\document\registry.db`. Temporary source
failures never remove the last indexed version. New versions are indexed before
the registry activates them, and the scheduler coalesces missed checks while
using SQLite locking and `max_instances=1` to avoid overlapping runs.

Migrate the legacy HTML JSON registry with a reviewable dry run:

```powershell
uv run python -m backend.app.worker.migrate_registry --dry-run
uv run python -m backend.app.worker.migrate_registry
```

These commands do not modify the JSON file. Records without verifiable vector
IDs remain failed migration records for review rather than being marked active.

### Start the website and worker together

The FastAPI application starts PAGASA and PHIVOLCS automatically in the same
APScheduler instance. It performs one check per source during API startup, then
repeats PAGASA every 12 hours and PHIVOLCS every hour. Set `PINECONE_API_KEY`
first, then run:

```powershell
$env:PINECONE_API_KEY="your-pinecone-key"
uv run uvicorn main:app --app-dir backend/app --reload
```

For a different registry database, set `TAMARAW_REGISTRY_DB`. To override the
forecast URL for testing, set `TAMARAW_PAGASA_FORECAST_URL`.

## OCR setup

The Python package `pytesseract` calls the Tesseract executable, which must also
be installed on the machine. On Windows, install Tesseract and either add its
install directory to `PATH` or set the `TESSERACT_CMD` environment variable to
the executable path. If OCR is required and Tesseract cannot run, indexing
fails explicitly instead of adding incomplete evidence.
