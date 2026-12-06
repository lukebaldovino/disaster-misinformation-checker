from __future__ import annotations

import asyncio
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[2]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


class RenderStartupIsolationTests(unittest.TestCase):
    def test_main_imports_and_runs_lifespan_without_worker_or_torch_packages(self) -> None:
        blocked = {
            "apscheduler": None,
            "apscheduler.triggers": None,
            "apscheduler.triggers.interval": None,
            "sentence_transformers": None,
            "torch": None,
            "pytesseract": None,
            "pymupdf": None,
            "trafilatura": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "latest_checks.db"
            with (
                patch.dict(
                    os.environ,
                    {
                        "TAMARAW_EMBEDDED_WORKERS_ENABLED": "0",
                        "TAMARAW_LATEST_CHECKS_DB": str(db_path),
                        "TAMARAW_DATABASE_URL": "",
                    },
                    clear=False,
                ),
                patch.dict(sys.modules, blocked),
            ):
                sys.modules.pop("main", None)
                app_main = importlib.import_module("main")

                self.assertEqual(app_main._parse_cors_origins(), ["http://127.0.0.1:5500", "http://localhost:5500"])

                async def run_lifespan() -> None:
                    with (
                        patch.object(app_main, "init_latest_checks_db") as init_db,
                        patch.object(app_main, "preload_embedding_model", return_value="onnx") as preload,
                        patch.object(app_main, "close_postgres_pools") as close_pools,
                    ):
                        async with app_main.lifespan(app_main.app):
                            health = await app_main.health_check()
                            self.assertEqual(health, {"status": "ok"})
                        init_db.assert_called_once()
                        preload.assert_called_once()
                        close_pools.assert_called_once()

                asyncio.run(run_lifespan())


if __name__ == "__main__":
    unittest.main()
