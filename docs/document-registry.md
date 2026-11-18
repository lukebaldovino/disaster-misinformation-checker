# SQLite Document Registry

The registry is the authoritative store for logical documents, cleaned-content
versions, ingestion state, and exact Pinecone vector mappings. It does not store
full text or embeddings.

## Schema

- `documents` stores one logical identity per `(source_id)`, including agency,
  URL, document type, and hazard.
- `document_versions` stores SHA-256 hashes of the final normalized text.
  Versions are `pending`, `processing`, `indexed`, `failed`, or `superseded`.
  A partial unique index permits only one active (`indexed`) version.
- `document_chunks` maps each version to unique Pinecone vector IDs.

Foreign keys are enabled on every connection. Deleting a logical document
cascades its owned history and mappings; ingestion never deletes documents or
vectors.

## Workflow

Source extractors continue to produce `ReportChunk` values. The shared
`IngestionManager` joins their cleaned text, hashes it, and asks the registry
for a version. An indexed hash returns without an embedding or Pinecone call.
For changed text, the manager marks a new version as processing, upserts new
vectors, records their IDs, and only then marks the new version indexed and
the old active version superseded. Any embedding/upsert error marks the new
version failed and leaves the previous indexed version unchanged.
The mapping and status transition are committed together in one SQLite
transaction.

Stable IDs are derived from agency plus a canonical URL or local source key.
This supports PAGASA, PHIVOLCS, NDRRMC, DENR-MGB, and future adapters in one
database. The existing JSON HTML registry remains a compatibility mirror for
the legacy HTML command; SQLite is authoritative for coordinated ingestion.
Use `backend.app.worker.migrate_registry` for a dry-run and idempotent import.
Records without verifiable vector IDs remain failed migration records for review.

## Worker state

The standalone worker stores source configuration and run outcomes in
`source_configs`, `ingestion_runs`, and `ingestion_run_documents`. `worker_locks`
prevents overlapping source checks and expires stale locks after an interrupted
process. Run a source once with
`uv run python -m backend.app.worker.worker --source PAGASA`, or start the
independent scheduler with `uv run python -m backend.app.worker.scheduler`.
The PAGASA adapter monitors the fixed official forecast PDF
`https://pubfiles.pagasa.dost.gov.ph/tamss/weather/pf.pdf`; the scheduler runs
at 04:30 and 16:30 in `Asia/Manila`. Its SHA-256 content hash detects
unchanged forecasts, while changed content receives a new version.

If the PDF request fails, the run is recorded as failed and the prior
`indexed` version remains active. Failed replacement attempts never supersede
the active version.

The default SQLite registry path is
`data\raw\document\registry.db`, resolved from the repository root rather than
the current working directory. Override it explicitly with `--registry-db` or
the `TAMARAW_REGISTRY_DB` environment variable.

## Run tests and visible demo

```powershell
uv run python -m unittest discover -s backend -p "test*.py"
uv run python scripts\test_registry_demo.py
```

The demo uses a temporary SQLite database and a mocked Pinecone writer. Its
output is based on actual registry queries and simulated writes/failures.

## Inspect with DB Browser for SQLite

Run a coordinated ingestion with the optional registry flag, then open that
file in DB Browser for SQLite:

```powershell
uv run python -m backend.app.rag.index_html --registry-db data\document_registry.db
uv run python -m backend.app.rag.index_pdfs --registry-db data\document_registry.db
```

The default commands remain unchanged. Library callers can alternatively pass
a `DocumentRegistry` instance to `index_html_sources` or `index_pdf_directory`.

Useful queries:

```sql
SELECT * FROM documents ORDER BY agency, source_id;

SELECT agency, COUNT(*) AS document_count
FROM documents GROUP BY agency ORDER BY agency;

SELECT d.agency, d.source_url, v.version_number, v.content_hash,
       v.status, v.fetched_at, v.indexed_at, v.error_message
FROM documents d JOIN document_versions v USING (document_id)
ORDER BY d.agency, d.source_url, v.version_number;

SELECT * FROM document_versions
WHERE status IN ('indexed', 'superseded')
ORDER BY document_id, version_number;

SELECT * FROM document_versions
WHERE status = 'failed'
ORDER BY fetched_at DESC;

SELECT d.agency, d.source_url, v.version_number, c.pinecone_vector_id
FROM documents d
JOIN document_versions v USING (document_id)
JOIN document_chunks c USING (version_id)
ORDER BY d.agency, d.source_url, v.version_number, c.chunk_id;
```

Existing ambiguous Pinecone vectors are intentionally not removed or guessed at
during this migration. Exact deletion remains an explicit, separately verified
operation.
