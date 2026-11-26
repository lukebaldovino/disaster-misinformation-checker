"""Audit, clean up, and migrate Pinecone vector metadata in sync with SQLite."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from backend.app.document_management.registry import DEFAULT_REGISTRY_PATH, DocumentRegistry
from backend.app.document_management.registry_models import VersionStatus

try:
    from services.temporal import compute_valid_until, parse_date_to_manila, to_epoch_seconds
except ImportError:
    from backend.app.services.temporal import compute_valid_until, parse_date_to_manila, to_epoch_seconds

from .retrieval import DEFAULT_INDEX_NAME, DEFAULT_NAMESPACE, PineconeRetriever

_ROUTE_PATTERN = re.compile(r"/bulletin/(activity-[a-z0-9]+)", re.IGNORECASE)


@dataclass
class CleanupPlan:
    """Reviewable manifest of Pinecone and SQLite cleanup/migration actions."""

    dry_run: bool
    delete_vector_ids: list[str] = field(default_factory=list)
    orphan_vector_ids: list[str] = field(default_factory=list)
    metadata_updates: list[dict[str, Any]] = field(default_factory=list)
    sqlite_document_updates: list[dict[str, Any]] = field(default_factory=list)
    sqlite_version_updates: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "summary": {
                "delete_vector_count": len(self.delete_vector_ids),
                "orphan_vector_count": len(self.orphan_vector_ids),
                "metadata_update_count": len(self.metadata_updates),
                "sqlite_document_update_count": len(self.sqlite_document_updates),
                "sqlite_version_update_count": len(self.sqlite_version_updates),
            },
            "delete_vector_ids": self.delete_vector_ids,
            "orphan_vector_ids": self.orphan_vector_ids,
            "metadata_updates": self.metadata_updates,
            "sqlite_document_updates": self.sqlite_document_updates,
            "sqlite_version_updates": self.sqlite_version_updates,
        }


def _volcano_route_and_bid(source_url: str | None) -> tuple[str | None, int]:
    if not source_url:
        return None, 0
    parsed = urlsplit(source_url)
    route_match = _ROUTE_PATTERN.search(parsed.path)
    route = route_match.group(1).lower() if route_match else None
    bid_raw = next(iter(parse_qs(parsed.query).get("bid", [])), "0")
    try:
        bid = int(bid_raw)
    except ValueError:
        bid = 0
    return route, bid


def _resolved_dates_from_pinecone_or_row(
    fetched_meta: dict[str, Any],
    row_published_date: str | None,
    row_fetched_at: str | None,
    temporal_scope: str,
) -> tuple[str | None, int | None, str | None, int | None]:
    raw_date = (
        fetched_meta.get("published_date")
        or fetched_meta.get("bulletin_date")
        or fetched_meta.get("date")
        or row_published_date
        or row_fetched_at
    )
    dt = parse_date_to_manila(str(raw_date)) if raw_date else None
    published_date = dt.date().isoformat() if dt else None
    published_ts = to_epoch_seconds(dt)
    valid_dt = compute_valid_until(temporal_scope=temporal_scope, issued_at=dt)
    valid_until = valid_dt.isoformat() if valid_dt else None
    valid_until_ts = int(valid_dt.timestamp()) if valid_dt else None
    return published_date, published_ts, valid_until, valid_until_ts


def build_cleanup_and_migration_plan(
    registry: DocumentRegistry,
    retriever: PineconeRetriever | None = None,
    *,
    legacy_json_path: Path | None = Path("data") / "document-registry.json",
    inspect_pinecone: bool = False,
    delete_orphans: bool = False,
    apply: bool = False,
) -> CleanupPlan:
    """Compute (and optionally apply) vector cleanup and metadata migration."""
    plan = CleanupPlan(dry_run=not apply)
    conn = registry.connection

    docs = conn.execute("SELECT * FROM documents ORDER BY document_id").fetchall()
    all_sqlite_vectors: set[str] = set()
    active_hashes_by_url: dict[str, set[str]] = defaultdict(set)

    # Identify the latest volcano bulletin per route so older daily ones become historical.
    volcano_by_route: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for doc in docs:
        doc_id = doc["document_id"]
        active = registry.active_version(doc_id)
        if active and doc["source_url"]:
            active_hashes_by_url[doc["source_url"]].add(active.content_hash)
        if doc_id.startswith("phivolcs_") or doc["document_type"] == "volcano bulletin":
            route, bid = _volcano_route_and_bid(doc["source_url"])
            if route:
                fetched = active.fetched_at if active else doc["created_at"]
                volcano_by_route[route].append((bid, str(fetched), doc_id))

    latest_volcano_doc_by_route: dict[str, str] = {}
    for route, entries in volcano_by_route.items():
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
        latest_volcano_doc_by_route[route] = entries[-1][2]

    # Collect vector metadata if Pinecone inspection is enabled.
    candidate_ids: list[str] = []
    version_vectors: dict[int, list[str]] = {}
    versions_rows = conn.execute("SELECT * FROM document_versions ORDER BY version_id").fetchall()
    for vrow in versions_rows:
        vid = int(vrow["version_id"])
        vids = registry.vector_ids(vid)
        version_vectors[vid] = vids
        all_sqlite_vectors.update(vids)
        if vrow["status"] == VersionStatus.INDEXED and not (vrow["is_deleted"] if "is_deleted" in vrow.keys() else 0):
            candidate_ids.extend(vids)

    fetched_vectors: dict[str, Any] = {}
    if inspect_pinecone and retriever is not None and candidate_ids:
        for start in range(0, len(candidate_ids), 100):
            fetched_vectors.update(retriever.fetch_vectors(candidate_ids[start : start + 100]))

    def _meta_for_doc_sample(vids: list[str]) -> dict[str, Any]:
        for vector_id in vids:
            entry = fetched_vectors.get(vector_id)
            if isinstance(entry, dict):
                return dict(entry.get("metadata") or {})
            if entry is not None:
                return dict(getattr(entry, "metadata", None) or {})
        return {}

    active_vector_ids_kept: set[str] = set()

    for doc in docs:
        doc_id = doc["document_id"]
        agency = doc["agency"]
        source_url = doc["source_url"]
        versions = registry.versions(doc_id)

        # 1. Delete old local public weather forecasts from Pinecone and retire in SQLite.
        if doc_id.startswith("public_weather_forecast_") or agency == "public-weather-forecast":
            for ver in versions:
                vids = version_vectors.get(ver.version_id, [])
                if not ver.is_deleted:
                    plan.delete_vector_ids.extend(vids)
                    plan.sqlite_version_updates.append(
                        {
                            "version_id": ver.version_id,
                            "document_id": doc_id,
                            "status": VersionStatus.SUPERSEDED,
                            "is_current": False,
                            "is_deleted": True,
                        }
                    )
            continue

        # Delete vectors belonging to already superseded versions that are not shared by an active version.
        active = registry.active_version(doc_id)
        active_vids = set(version_vectors.get(active.version_id, [])) if active else set()
        for ver in versions:
            if ver.status == VersionStatus.SUPERSEDED and not ver.is_deleted:
                stale_vids = [vid for vid in version_vectors.get(ver.version_id, []) if vid not in active_vids]
                if stale_vids:
                    plan.delete_vector_ids.extend(stale_vids)
                plan.sqlite_version_updates.append(
                    {
                        "version_id": ver.version_id,
                        "document_id": doc_id,
                        "is_current": False,
                        "is_deleted": bool(stale_vids),
                    }
                )

        if active is None or active.is_deleted:
            continue

        vids = version_vectors.get(active.version_id, [])
        sample_meta = _meta_for_doc_sample(vids)

        # 2. Preserve 11 PAGASA TCB PDFs as historical (is_current=False, temporal_scope="historical").
        if doc_id.startswith("tcb_") or agency == "TCB":
            pub_date, pub_ts, _, _ = _resolved_dates_from_pinecone_or_row(
                sample_meta, active.published_date, active.fetched_at, "historical"
            )
            plan.sqlite_document_updates.append(
                {"document_id": doc_id, "agency": "PAGASA", "temporal_scope": "historical"}
            )
            plan.sqlite_version_updates.append(
                {
                    "version_id": active.version_id,
                    "document_id": doc_id,
                    "status": VersionStatus.SUPERSEDED,
                    "is_current": False,
                    "published_date": pub_date,
                }
            )
            update_payload: dict[str, Any] = {
                "agency": "PAGASA",
                "temporal_scope": "historical",
                "is_current": False,
                "is_active": False,
                "is_test": False,
            }
            if pub_date:
                update_payload["published_date"] = pub_date
            if pub_ts is not None:
                update_payload["published_ts"] = pub_ts
            for vid in vids:
                plan.metadata_updates.append({"id": vid, "set_metadata": update_payload})
            active_vector_ids_kept.update(vids)
            continue

        # 3. Handle PHIVOLCS daily volcano bulletins: keep only latest bid per route as current.
        if doc_id.startswith("phivolcs_") or doc["document_type"] == "volcano bulletin":
            route, _ = _volcano_route_and_bid(source_url)
            is_latest = bool(route and latest_volcano_doc_by_route.get(route) == doc_id)
            target_scope = "volcano_bulletin" if is_latest else "historical"
            stream_key = f"PHIVOLCS:volcano:{route}" if route else None
            pub_date, pub_ts, valid_until, valid_until_ts = _resolved_dates_from_pinecone_or_row(
                sample_meta, active.published_date, active.fetched_at, "volcano_bulletin"
            )
            plan.sqlite_document_updates.append(
                {
                    "document_id": doc_id,
                    "agency": "PHIVOLCS",
                    "temporal_scope": target_scope,
                    "stream_key": stream_key,
                }
            )
            plan.sqlite_version_updates.append(
                {
                    "version_id": active.version_id,
                    "document_id": doc_id,
                    "status": VersionStatus.INDEXED if is_latest else VersionStatus.SUPERSEDED,
                    "is_current": is_latest,
                    "published_date": pub_date,
                    "valid_until": valid_until if is_latest else None,
                }
            )
            update_payload = {
                "agency": "PHIVOLCS",
                "temporal_scope": target_scope,
                "is_current": is_latest,
                "is_active": is_latest,
                "is_test": False,
            }
            if pub_date:
                update_payload["published_date"] = pub_date
            if pub_ts is not None:
                update_payload["published_ts"] = pub_ts
            if is_latest and valid_until:
                update_payload["valid_until"] = valid_until
            if is_latest and valid_until_ts is not None:
                update_payload["valid_until_ts"] = valid_until_ts
            for vid in vids:
                plan.metadata_updates.append({"id": vid, "set_metadata": update_payload})
            active_vector_ids_kept.update(vids)
            continue

        # 4. Repair guides & PHIVOLCS HTML earthquake scrape, and backfill active PAGASA daily forecast.
        if doc_id.startswith("guides_") or agency == "guides":
            plan.sqlite_document_updates.append(
                {"document_id": doc_id, "agency": "PHIVOLCS", "temporal_scope": "evergreen_guide"}
            )
            plan.sqlite_version_updates.append(
                {"version_id": active.version_id, "document_id": doc_id, "is_current": True}
            )
            update_payload = {
                "agency": "PHIVOLCS",
                "temporal_scope": "evergreen_guide",
                "is_current": True,
                "is_active": True,
                "is_test": False,
            }
            for vid in vids:
                plan.metadata_updates.append({"id": vid, "set_metadata": update_payload})
            active_vector_ids_kept.update(vids)
            continue

        if doc_id.startswith("unknown_") or (source_url and "phivolcs.dost.gov.ph" in source_url):
            pub_date, pub_ts, _, _ = _resolved_dates_from_pinecone_or_row(
                sample_meta, active.published_date, active.fetched_at, "earthquake_advisory"
            )
            plan.sqlite_document_updates.append(
                {
                    "document_id": doc_id,
                    "agency": "PHIVOLCS",
                    "temporal_scope": "earthquake_advisory",
                }
            )
            plan.sqlite_version_updates.append(
                {
                    "version_id": active.version_id,
                    "document_id": doc_id,
                    "is_current": True,
                    "published_date": pub_date,
                }
            )
            update_payload = {
                "agency": "PHIVOLCS",
                "temporal_scope": "earthquake_advisory",
                "is_current": True,
                "is_active": True,
                "is_test": False,
            }
            if pub_date:
                update_payload["published_date"] = pub_date
            if pub_ts is not None:
                update_payload["published_ts"] = pub_ts
            for vid in vids:
                plan.metadata_updates.append({"id": vid, "set_metadata": update_payload})
            active_vector_ids_kept.update(vids)
            continue

        if doc_id.startswith("pagasa_") or agency == "PAGASA":
            pub_date, pub_ts, valid_until, valid_until_ts = _resolved_dates_from_pinecone_or_row(
                sample_meta, active.published_date, active.fetched_at, "daily_forecast"
            )
            plan.sqlite_document_updates.append(
                {"document_id": doc_id, "agency": "PAGASA", "temporal_scope": "daily_forecast"}
            )
            plan.sqlite_version_updates.append(
                {
                    "version_id": active.version_id,
                    "document_id": doc_id,
                    "is_current": True,
                    "published_date": pub_date,
                    "valid_until": valid_until,
                }
            )
            update_payload = {
                "agency": "PAGASA",
                "temporal_scope": "daily_forecast",
                "is_current": True,
                "is_active": True,
                "is_test": False,
            }
            if pub_date:
                update_payload["published_date"] = pub_date
            if pub_ts is not None:
                update_payload["published_ts"] = pub_ts
            if valid_until:
                update_payload["valid_until"] = valid_until
            if valid_until_ts is not None:
                update_payload["valid_until_ts"] = valid_until_ts
            for vid in vids:
                plan.metadata_updates.append({"id": vid, "set_metadata": update_payload})
            active_vector_ids_kept.update(vids)

    # 5. Unmigrated legacy vectors from data/document-registry.json (e.g., old b9789fb0... chunks).
    if legacy_json_path and legacy_json_path.exists():
        data = json.loads(legacy_json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for records in data.values():
                if not isinstance(records, list):
                    continue
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    source_url = record.get("source_url")
                    content_hash = record.get("content_hash")
                    vids = record.get("vector_ids") or []
                    active_hashes = active_hashes_by_url.get(source_url or "", set())
                    if content_hash and content_hash not in active_hashes:
                        for vid in vids:
                            if isinstance(vid, str) and vid not in active_vector_ids_kept:
                                plan.delete_vector_ids.append(vid)

    # 6. Audit Pinecone namespace for orphan vectors not present in SQLite document_chunks.
    if inspect_pinecone and retriever is not None:
        pinecone_ids = retriever.list_vector_ids()
        known_to_delete = set(plan.delete_vector_ids)
        for vid in pinecone_ids:
            if vid not in all_sqlite_vectors and vid not in known_to_delete:
                plan.orphan_vector_ids.append(vid)
                if delete_orphans:
                    plan.delete_vector_ids.append(vid)

    plan.delete_vector_ids = list(dict.fromkeys(plan.delete_vector_ids))
    plan.orphan_vector_ids = list(dict.fromkeys(plan.orphan_vector_ids))

    if apply:
        if retriever is not None:
            for item in plan.metadata_updates:
                retriever.update_metadata(item["id"], item["set_metadata"])
            for start in range(0, len(plan.delete_vector_ids), 100):
                retriever.delete_vectors(plan.delete_vector_ids[start : start + 100])

        for doc_update in plan.sqlite_document_updates:
            registry.update_document_metadata(
                doc_update["document_id"],
                agency=doc_update.get("agency"),
                temporal_scope=doc_update.get("temporal_scope"),
                stream_key=doc_update.get("stream_key"),
            )
        for ver_update in plan.sqlite_version_updates:
            registry.mark_version_lifecycle(
                ver_update["version_id"],
                status=ver_update.get("status"),
                is_current=ver_update.get("is_current"),
                is_deleted=ver_update.get("is_deleted"),
                valid_until=ver_update.get("valid_until"),
                published_date=ver_update.get("published_date"),
            )

    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-db", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--legacy-json", type=Path, default=Path("data") / "document-registry.json")
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME)
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    parser.add_argument("--inspect-pinecone", action="store_true", help="Fetch metadata & list namespace vectors from Pinecone")
    parser.add_argument("--delete-orphans", action="store_true", help="Include orphan Pinecone vectors in deletion")
    parser.add_argument("--apply", action="store_true", help="Apply deletions and updates (default is dry-run)")
    parser.add_argument("--manifest-out", type=Path, help="Optional JSON path to save the audit manifest")
    args = parser.parse_args()

    retriever = (
        PineconeRetriever(index_name=args.index_name, namespace=args.namespace)
        if (args.inspect_pinecone or args.apply)
        else None
    )
    with DocumentRegistry(args.registry_db) as registry:
        plan = build_cleanup_and_migration_plan(
            registry,
            retriever,
            legacy_json_path=args.legacy_json,
            inspect_pinecone=args.inspect_pinecone or args.apply,
            delete_orphans=args.delete_orphans,
            apply=args.apply,
        )

    rendered = json.dumps(plan.to_dict(), indent=2)
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

