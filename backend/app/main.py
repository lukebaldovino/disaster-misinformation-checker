import asyncio
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Support both `uvicorn main:app --app-dir backend/app` and
# `python backend/app/main.py` from any working directory.
APP_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = APP_DIR.parents[1]
for import_path in (str(REPOSITORY_ROOT), str(APP_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

load_dotenv(REPOSITORY_ROOT / ".env")

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from api.routes.checker import router
from db.postgres import close_postgres_pools
from rag.embeddings import preload_embedding_model
from services.latest_checks_db import delete_expired_checks, init_latest_checks_db

LOGGER = logging.getLogger("tamaraw.api")
FRONTEND_DIR = REPOSITORY_ROOT / "frontend"
_FRONTEND_TOP_LEVEL_FILES = frozenset(
    {
        "config.js",
        "style.css",
        "app.js",
        "api.js",
        "result-renderer.js",
        "latest-checks.js",
        "share-card.js",
    }
)
DEFAULT_MAX_REQUEST_BYTES = 16384
DEFAULT_CORS_ORIGINS = ("http://127.0.0.1:5500", "http://localhost:5500")
DEFAULT_FORECAST_URL = "https://pubfiles.pagasa.dost.gov.ph/tamss/weather/pf.pdf"


def _embedded_workers_enabled() -> bool:
    return os.getenv("TAMARAW_EMBEDDED_WORKERS_ENABLED", "0").strip() == "1"


def _max_request_bytes() -> int:
    raw = os.getenv("TAMARAW_MAX_REQUEST_BYTES", str(DEFAULT_MAX_REQUEST_BYTES))
    try:
        return max(1024, int(raw))
    except ValueError:
        return DEFAULT_MAX_REQUEST_BYTES


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("TAMARAW_CORS_ORIGINS", ",".join(DEFAULT_CORS_ORIGINS))
    origins: list[str] = []
    for entry in raw.split(","):
        origin = entry.strip().rstrip("/")
        if not origin:
            continue
        if origin == "*":
            LOGGER.warning("Ignoring wildcard '*' in TAMARAW_CORS_ORIGINS.")
            continue
        if origin.startswith(("http://", "https://")):
            origins.append(origin)
        else:
            LOGGER.warning("Ignoring invalid CORS origin entry: %s", origin)
    return origins or list(DEFAULT_CORS_ORIGINS)


class RequestSizeLimitMiddleware:
    """Reject oversized POST bodies on check endpoints before JSON parsing."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        if not path.startswith("/api/check"):
            await self.app(scope, receive, send)
            return

        max_bytes = _max_request_bytes()
        headers = {
            key.lower(): value
            for key, value in scope.get("headers", [])
        }
        raw_content_length = headers.get(b"content-length")
        if raw_content_length is not None:
            try:
                if int(raw_content_length) > max_bytes:
                    await _send_payload_too_large(send)
                    return
            except ValueError:
                pass

        buffered_chunks: list[bytes] = []
        total_bytes = 0
        more_body = True
        while more_body:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue
            chunk = message.get("body", b"")
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                await _send_payload_too_large(send)
                return
            buffered_chunks.append(chunk)
            more_body = bool(message.get("more_body", False))

        full_body = b"".join(buffered_chunks)
        consumed = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal consumed
            if not consumed:
                consumed = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


async def _send_payload_too_large(send: Any) -> None:
    body = json.dumps({"detail": "Request payload is too large."}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status.HTTP_413_CONTENT_TOO_LARGE,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _cleanup_expired_checks_job() -> None:
    try:
        deleted = delete_expired_checks()
        if deleted:
            LOGGER.info("Deleted %s expired public check records", deleted)
    except Exception as exc:
        LOGGER.error("Expired public checks cleanup failed (%s)", type(exc).__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        await asyncio.to_thread(init_latest_checks_db)
    except Exception as exc:
        LOGGER.error("Failed to initialize latest_checks database (%s)", type(exc).__name__)

    try:
        active_backend = await asyncio.to_thread(preload_embedding_model)
        LOGGER.info("Embedding backend initialized: %s", active_backend)
    except Exception as exc:
        LOGGER.error("Failed to preload embedding model (%s)", type(exc).__name__)

    scheduler = None
    registry = None
    if _embedded_workers_enabled():
        from apscheduler.triggers.interval import IntervalTrigger
        from backend.app.document_management.registry import (
            DEFAULT_REGISTRY_PATH,
            DocumentRegistry,
        )
        from backend.app.worker.scheduler import build_scheduler

        registry_path = Path(os.getenv("TAMARAW_REGISTRY_DB", DEFAULT_REGISTRY_PATH))
        forecast_url = os.getenv("TAMARAW_PAGASA_FORECAST_URL", DEFAULT_FORECAST_URL)
        pagasa_interval = int(os.getenv("TAMARAW_PAGASA_INTERVAL_SECONDS", "43200"))
        phivolcs_interval = int(os.getenv("TAMARAW_PHIVOLCS_INTERVAL_SECONDS", "3600"))
        phivolcs_verify: str | bool | None = os.getenv("TAMARAW_CA_BUNDLE")
        if os.getenv("TAMARAW_INSECURE_TLS") == "1":
            phivolcs_verify = False
            LOGGER.warning(
                "TAMARAW_INSECURE_TLS=1 is set; TLS certificate verification is disabled for embedded workers."
            )

        registry = DocumentRegistry(registry_path)
        registry.upsert_source_config(
            "PAGASA", "PAGASA", "pagasa", check_interval_seconds=pagasa_interval
        )
        registry.upsert_source_config(
            "PHIVOLCS", "PHIVOLCS", "phivolcs_wovodat", check_interval_seconds=phivolcs_interval
        )
        scheduler = build_scheduler(
            registry,
            index_url=forecast_url,
            background=True,
            registry_path=registry_path,
            pagasa_interval_seconds=pagasa_interval,
            phivolcs_interval_seconds=phivolcs_interval,
            phivolcs_verify=phivolcs_verify,
        )
        scheduler.add_job(
            scheduler.get_job("source:PAGASA").func,
            "date",
            run_date=None,
            id="source:PAGASA:startup",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )
        scheduler.add_job(
            scheduler.get_job("source:PHIVOLCS").func,
            "date",
            run_date=None,
            id="source:PHIVOLCS:startup",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )
        scheduler.add_job(
            _cleanup_expired_checks_job,
            IntervalTrigger(hours=24, timezone="UTC"),
            id="maintenance:latest_checks_cleanup",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
            misfire_grace_time=3600,
        )
        scheduler.add_job(
            _cleanup_expired_checks_job,
            "date",
            run_date=None,
            id="maintenance:latest_checks_cleanup:startup",
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )
        scheduler.start()
        LOGGER.info(
            "Embedded workers started: PAGASA every %s seconds; PHIVOLCS every %s seconds",
            pagasa_interval,
            phivolcs_interval,
        )
    else:
        LOGGER.info("Embedded ingestion workers disabled (TAMARAW_EMBEDDED_WORKERS_ENABLED=0).")

    try:
        yield
    finally:
        if scheduler is not None:
            scheduler.shutdown(wait=True)
        if registry is not None:
            registry.close()
        close_postgres_pools()


app = FastAPI(lifespan=lifespan)
cors_origins = _parse_cors_origins()
app.add_middleware(RequestSizeLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
    expose_headers=["Retry-After"],
)
app.include_router(router, prefix="/api")


@app.get("/api/health")
async def health_check():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    return {"message": "Tama Raw API"}


@app.get("/checks/{public_id}", include_in_schema=False)
async def serve_shared_check_page(public_id: str):
    index_path = FRONTEND_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frontend not found.")


if (FRONTEND_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")
if (FRONTEND_DIR / "vendor").is_dir():
    app.mount("/vendor", StaticFiles(directory=FRONTEND_DIR / "vendor"), name="vendor")


@app.get("/{filename}", include_in_schema=False)
async def serve_frontend_file(filename: str):
    if filename not in _FRONTEND_TOP_LEVEL_FILES:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    file_path = FRONTEND_DIR / filename
    if not file_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    return FileResponse(file_path)
