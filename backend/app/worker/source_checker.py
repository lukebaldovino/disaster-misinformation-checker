from __future__ import annotations

import logging
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path
from time import sleep
from urllib.parse import urlparse

import requests

from backend.app.document_management.hashing import stable_document_id
from backend.app.document_management.ingestion_manager import IndexerWriter, IngestionManager
from backend.app.document_management.registry import DocumentRegistry
from backend.app.document_management.registry_models import DocumentIdentity
from backend.app.rag.html_ingestion import document_chunks, extract_url_document
from backend.app.rag.index_pdfs import collect_pdf_chunks
from backend.app.rag.retrieval import index_chunks
from backend.app.services.temporal import compute_valid_until, now_manila, parse_date_to_manila, to_epoch_seconds

from .adapters.base import SourceAdapter, fetch_source
from .models import DiscoveredDocument, DiscoveryResult

LOGGER = logging.getLogger("tamaraw.worker.source_checker")


class SourceChecker:
    def __init__(
        self,
        registry: DocumentRegistry,
        *,
        indexer=index_chunks,
        vector_writer=None,
        attempts: int = 3,
        backoff_seconds: float = 1,
        fetch_timeout: float = 20,
    ) -> None:
        if attempts <= 0 or backoff_seconds < 0 or fetch_timeout <= 0:
            raise ValueError("attempts and fetch_timeout must be positive; backoff_seconds must not be negative")
        self.registry = registry
        self.indexer = indexer
        self.vector_writer = vector_writer
        self.attempts = attempts
        self.backoff_seconds = backoff_seconds
        self.fetch_timeout = fetch_timeout

    def run(self, source_id: str, adapter: SourceAdapter, *, dry_run: bool = False) -> dict[str, int | str | list[str]]:
        run_id = str(uuid.uuid4())
        self.registry.start_run(run_id, source_id)
        processed = skipped = 0
        errors: list[str] = []
        try:
            result = self._discover(adapter)
            if result.unavailable:
                errors.append(result.message or "source unavailable")
                self.registry.finish_run(
                    run_id, status="failed", discovered=0, processed=0, skipped=0, errors=errors
                )
                return {"run_id": run_id, "status": "failed", "discovered": 0, "processed": 0, "skipped": 0, "errors": errors}
            for document in result.documents:
                agency = getattr(adapter, "source_name", source_id)
                doc_id = stable_document_id(agency, document.source_key or document.source_url)
                try:
                    outcome = self._process_document(
                        document, agency=agency, dry_run=dry_run
                    )
                    if outcome == "processed":
                        processed += 1
                    else:
                        skipped += 1
                    self.registry.record_run_document(
                        run_id,
                        document.source_url,
                        status=outcome,
                        document_id=doc_id,
                    )
                except (OSError, RuntimeError, ValueError, requests.RequestException) as exc:
                    message = f"{document.source_url}: {exc}"
                    LOGGER.warning("Document ingestion failed (%s): %s", doc_id, exc)
                    errors.append(message)
                    self.registry.record_run_document(
                        run_id,
                        document.source_url,
                        status="failed",
                        document_id=doc_id,
                        error_message=str(exc),
                    )
            status = "failed" if errors and not processed and not skipped else "partial" if errors else "succeeded"
            LOGGER.info(
                "Source run finished: source=%s run_id=%s status=%s discovered=%s processed=%s skipped=%s errors=%s",
                source_id,
                run_id,
                status,
                len(result.documents),
                processed,
                skipped,
                len(errors),
            )
            self.registry.finish_run(
                run_id, status=status, discovered=len(result.documents),
                processed=processed, skipped=skipped, errors=errors,
            )
            return {
                "run_id": run_id, "status": status, "discovered": len(result.documents),
                "processed": processed, "skipped": skipped, "errors": errors,
            }
        except Exception as exc:
            self.registry.finish_run(
                run_id, status="failed", discovered=0, processed=processed,
                skipped=skipped, errors=[str(exc)],
            )
            raise

    def _discover(self, adapter: SourceAdapter) -> DiscoveryResult:
        last_error: Exception | None = None
        for attempt in range(self.attempts):
            try:
                return adapter.discover()
            except (OSError, RuntimeError, requests.RequestException) as exc:
                last_error = exc
                if attempt + 1 < self.attempts:
                    sleep(self.backoff_seconds * (2**attempt))
        return DiscoveryResult((), unavailable=True, message=str(last_error))

    def _process_document(self, document: DiscoveredDocument, *, agency: str, dry_run: bool) -> str:
        identity = DocumentIdentity(
            source_id=stable_document_id(agency, document.source_key or document.source_url),
            source_url=document.source_url,
            agency=agency,
            document_type=document.document_type,
            hazard_type=document.hazard_type or ("volcano" if agency == "PHIVOLCS" else None),
            temporal_scope=document.temporal_scope,
            stream_key=document.stream_key,
        )
        if document.document_type == "report" or document.source_url.lower().split("?", 1)[0].endswith(".pdf"):
            response = fetch_source(
                document.source_url,
                timeout=self.fetch_timeout,
                verify=document.verify,
            )
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / (Path(urlparse(document.source_url).path).name or "source.pdf")
                path.write_bytes(response.content)
                chunks, _ = collect_pdf_chunks(path)
        else:
            html = extract_url_document(
                document.source_url, agency=agency, hazard_type=document.hazard_type,
                document_type=document.document_type, check_robots=False,
                verify=document.verify,
            )
            chunks = document_chunks(html)
        if not chunks:
            raise ValueError("no usable chunks extracted")
        resolved_scope = document.temporal_scope or (
            "volcano_bulletin" if agency == "PHIVOLCS" else "daily_forecast" if agency == "PAGASA" else None
        )
        anchor_date_str = document.published_date or chunks[0].published_date or chunks[0].date or document.bulletin_date
        parsed_dt = parse_date_to_manila(anchor_date_str) or now_manila()
        resolved_published_date = parsed_dt.date().isoformat()
        resolved_published_ts = chunks[0].published_ts or to_epoch_seconds(parsed_dt)
        resolved_valid_dt = (
            parse_date_to_manila(chunks[0].valid_until)
            if chunks[0].valid_until
            else compute_valid_until(temporal_scope=resolved_scope, issued_at=parsed_dt)
        )
        resolved_valid_until = resolved_valid_dt.isoformat() if resolved_valid_dt else None
        resolved_valid_ts = int(resolved_valid_dt.timestamp()) if resolved_valid_dt else None

        chunks = [
            replace(
                chunk,
                title=chunk.title or document.title,
                date=chunk.date or document.bulletin_date,
                url=chunk.url or document.source_url,
                volcano_name=chunk.volcano_name or document.volcano_name,
                hazard_type=chunk.hazard_type or document.hazard_type,
                document_type=chunk.document_type or document.document_type,
                published_date=chunk.published_date or resolved_published_date,
                published_ts=chunk.published_ts or resolved_published_ts,
                valid_until=chunk.valid_until or resolved_valid_until,
                valid_until_ts=chunk.valid_until_ts or resolved_valid_ts,
                temporal_scope=chunk.temporal_scope or resolved_scope,
                is_current=True if chunk.is_current is None else chunk.is_current,
                is_active=True,
                bulletin_id=chunk.bulletin_id or document.bulletin_id,
                bulletin_date=chunk.bulletin_date or document.bulletin_date,
                language=chunk.language or document.language,
                source_type="volcano bulletin" if agency == "PHIVOLCS" else chunk.source_type,
            )
            for chunk in chunks
        ]
        if dry_run:
            return "skipped"
        writer = self.vector_writer or IndexerWriter(self.indexer)
        manager = IngestionManager(self.registry, writer)
        result = manager.ingest(
            identity,
            chunks,
            [],
            published_date=resolved_published_date,
            valid_until=resolved_valid_until,
            is_current=True,
        )
        return "skipped" if not result.created else "processed"
