"""Purge expired public verification checks (>30 days old) from Latest Checks store."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend" / "app") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend" / "app"))

load_dotenv(REPO_ROOT / ".env")

from backend.app.db.postgres import close_postgres_pools
from backend.app.services.latest_checks_db import delete_expired_checks

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("tamaraw.cleanup")


def main() -> None:
    try:
        deleted = delete_expired_checks()
        LOGGER.info("Deleted %s expired public check records.", deleted)
    finally:
        close_postgres_pools()


if __name__ == "__main__":
    main()
