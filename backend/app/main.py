import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

# Support both `uvicorn main:app --app-dir backend/app` and
# `python backend/app/main.py` from any working directory.
APP_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = APP_DIR.parents[1]
for import_path in (str(REPOSITORY_ROOT), str(APP_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

load_dotenv(REPOSITORY_ROOT / ".env")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes.checker import router
from backend.app.document_management.registry import (
    DEFAULT_REGISTRY_PATH,
    DocumentRegistry,
)
from backend.app.worker.scheduler import DEFAULT_FORECAST_URL, build_scheduler

LOGGER = logging.getLogger("tamaraw.api")
REGISTRY_PATH = Path(os.getenv("TAMARAW_REGISTRY_DB", DEFAULT_REGISTRY_PATH))
FORECAST_URL = os.getenv("TAMARAW_PAGASA_FORECAST_URL", DEFAULT_FORECAST_URL)
PAGASA_INTERVAL_SECONDS = int(os.getenv("TAMARAW_PAGASA_INTERVAL_SECONDS", "43200"))
PHIVOLCS_INTERVAL_SECONDS = int(os.getenv("TAMARAW_PHIVOLCS_INTERVAL_SECONDS", "3600"))
PHIVOLCS_VERIFY: str | bool | None = os.getenv("TAMARAW_CA_BUNDLE")
if os.getenv("TAMARAW_INSECURE_TLS") == "1":
    PHIVOLCS_VERIFY = False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry = DocumentRegistry(REGISTRY_PATH)
    registry.upsert_source_config(
        "PAGASA", "PAGASA", "pagasa", check_interval_seconds=PAGASA_INTERVAL_SECONDS
    )
    registry.upsert_source_config(
        "PHIVOLCS", "PHIVOLCS", "phivolcs_wovodat", check_interval_seconds=PHIVOLCS_INTERVAL_SECONDS
    )
    scheduler = build_scheduler(
        registry,
        index_url=FORECAST_URL,
        background=True,
        registry_path=REGISTRY_PATH,
        pagasa_interval_seconds=PAGASA_INTERVAL_SECONDS,
        phivolcs_interval_seconds=PHIVOLCS_INTERVAL_SECONDS,
        phivolcs_verify=PHIVOLCS_VERIFY,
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
    scheduler.start()
    LOGGER.info(
        "Workers started: PAGASA every %s seconds; PHIVOLCS every %s seconds",
        PAGASA_INTERVAL_SECONDS,
        PHIVOLCS_INTERVAL_SECONDS,
    )
    try:
        yield
    finally:
        scheduler.shutdown(wait=True)
        registry.close()


app = FastAPI(lifespan=lifespan)
cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "TAMARAW_CORS_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)
app.include_router(router, prefix="/api")


@app.get("/")
async def read_root():
    return {"message": "Hello World"}