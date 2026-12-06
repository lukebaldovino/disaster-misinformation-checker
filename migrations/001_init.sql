-- Tama Raw — Supabase PostgreSQL initial schema & RLS configuration
-- Safe to run multiple times (idempotent).

-- ============================================================
-- 1. Document Registry Tables (replaces data/document_registry.db)
-- ============================================================

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL UNIQUE,
    source_url TEXT,
    agency TEXT NOT NULL,
    document_type TEXT,
    hazard_type TEXT,
    temporal_scope TEXT,
    stream_key TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS documents_by_agency
    ON documents(agency);

CREATE INDEX IF NOT EXISTS documents_by_stream
    ON documents(stream_key);

CREATE TABLE IF NOT EXISTS document_versions (
    version_id BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'indexed', 'failed', 'superseded')),
    published_date TEXT,
    fetched_at TIMESTAMPTZ NOT NULL,
    indexed_at TIMESTAMPTZ,
    error_message TEXT,
    valid_until TEXT,
    is_current BOOLEAN NOT NULL DEFAULT TRUE,
    is_test BOOLEAN NOT NULL DEFAULT FALSE,
    is_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE(document_id, version_number),
    UNIQUE(document_id, content_hash)
);

CREATE UNIQUE INDEX IF NOT EXISTS one_active_version
    ON document_versions(document_id)
    WHERE status = 'indexed';

CREATE INDEX IF NOT EXISTS versions_by_document
    ON document_versions(document_id, version_number);

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id BIGSERIAL PRIMARY KEY,
    version_id BIGINT NOT NULL REFERENCES document_versions(version_id) ON DELETE CASCADE,
    pinecone_vector_id TEXT NOT NULL UNIQUE,
    UNIQUE(version_id, pinecone_vector_id)
);

CREATE INDEX IF NOT EXISTS chunks_by_version
    ON document_chunks(version_id);

CREATE TABLE IF NOT EXISTS schema_info (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS source_configs (
    source_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL UNIQUE,
    adapter_key TEXT NOT NULL,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    check_interval_seconds INTEGER NOT NULL CHECK (check_interval_seconds > 0),
    timeout_seconds DOUBLE PRECISION NOT NULL DEFAULT 20 CHECK (timeout_seconds > 0),
    last_successful_check TIMESTAMPTZ,
    next_scheduled_check TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS due_sources
    ON source_configs(enabled, next_scheduled_check);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'partial', 'failed')),
    documents_discovered INTEGER NOT NULL DEFAULT 0,
    documents_processed INTEGER NOT NULL DEFAULT 0,
    documents_skipped INTEGER NOT NULL DEFAULT 0,
    errors TEXT
);

CREATE INDEX IF NOT EXISTS runs_by_source
    ON ingestion_runs(source_id, started_at);

CREATE TABLE IF NOT EXISTS ingestion_run_documents (
    run_id TEXT NOT NULL REFERENCES ingestion_runs(run_id) ON DELETE CASCADE,
    document_id TEXT,
    source_url TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('processed', 'skipped', 'failed', 'unavailable')),
    error_message TEXT,
    PRIMARY KEY (run_id, source_url)
);

CREATE TABLE IF NOT EXISTS worker_locks (
    lock_key TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    acquired_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL
);

-- ============================================================
-- 2. Public Latest Checks Table (replaces backend/data/latest_checks.db)
--    Zero user IP or PII tracking columns.
-- ============================================================

CREATE TABLE IF NOT EXISTS claim_checks (
    id BIGSERIAL PRIMARY KEY,
    public_id UUID NOT NULL UNIQUE,
    claim TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT_EVIDENCE')),
    summary TEXT NOT NULL,
    thumbnail_category TEXT NOT NULL CHECK (thumbnail_category IN (
        'Earthquake',
        'Typhoon / Tropical Cyclone',
        'Flood / Heavy Rainfall',
        'Volcano',
        'Tsunami',
        'Landslide',
        'Other / General Disaster'
    )),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_claim_checks_public_id
    ON claim_checks(public_id);

CREATE INDEX IF NOT EXISTS idx_claim_checks_created_at
    ON claim_checks(created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_claim_checks_verdict_created_at
    ON claim_checks(verdict, created_at DESC, id DESC);

CREATE INDEX IF NOT EXISTS idx_claim_checks_expires_at
    ON claim_checks(expires_at);

-- ============================================================
-- 3. Row Level Security (Deny-all for Supabase Data API anon/authenticated)
--    Backend & GitHub Actions connect directly via PostgreSQL pooler role.
-- ============================================================

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE schema_info ENABLE ROW LEVEL SECURITY;
ALTER TABLE source_configs ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_run_documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE worker_locks ENABLE ROW LEVEL SECURITY;
ALTER TABLE claim_checks ENABLE ROW LEVEL SECURITY;

-- Optional (run manually in Supabase SQL Editor if pg_trgm / pg_cron are enabled):
-- CREATE EXTENSION IF NOT EXISTS pg_trgm;
-- CREATE INDEX IF NOT EXISTS idx_claim_checks_claim_trgm ON claim_checks USING gin (LOWER(claim) gin_trgm_ops);
-- SELECT cron.schedule('purge-expired-claim-checks', '15 17 * * *', $$DELETE FROM public.claim_checks WHERE expires_at <= NOW()$$);
