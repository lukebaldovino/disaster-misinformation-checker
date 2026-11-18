import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Support both `uvicorn main:app --app-dir backend/app` and
# `python backend/app/main.py` from any working directory.
APP_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = APP_DIR.parents[1]
for import_path in (str(REPOSITORY_ROOT), str(APP_DIR)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

from fastapi import FastAPI
from api.routes.checker import router
from backend.app.document_management.registry import (
    DEFAULT_REGISTRY_PATH,
    DocumentRegistry,
)
from backend.app.worker.scheduler import DEFAULT_FORECAST_URL, build_scheduler

LOGGER = logging.getLogger("tamaraw.api")
REGISTRY_PATH = Path(os.getenv("TAMARAW_REGISTRY_DB", DEFAULT_REGISTRY_PATH))
FORECAST_URL = os.getenv("TAMARAW_PAGASA_FORECAST_URL", DEFAULT_FORECAST_URL)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry = DocumentRegistry(REGISTRY_PATH)
    registry.upsert_source_config(
        "PAGASA", "PAGASA", "pagasa", check_interval_seconds=43200
    )
    scheduler = build_scheduler(
        registry,
        index_url=FORECAST_URL,
        background=True,
        registry_path=REGISTRY_PATH,
    )
    scheduler.add_job(
        scheduler.get_job("source:PAGASA").func,
        "date",
        run_date=None,
        id="source:PAGASA:startup",
        max_instances=1,
        replace_existing=True,
    )
    scheduler.start()
    LOGGER.info("PAGASA worker started with immediate run and 04:30/16:30 Asia/Manila schedule")
    try:
        yield
    finally:
        scheduler.shutdown(wait=True)
        registry.close()


app = FastAPI(lifespan=lifespan)
app.include_router(router, prefix="/api")


@app.get("/")
async def read_root():
    return {"message": "Hello World"}