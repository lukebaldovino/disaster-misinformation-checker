import json
import tempfile
import unittest
from pathlib import Path

from backend.app.document_management.registry import DocumentRegistry
from backend.app.document_management.registry_models import DocumentIdentity, VersionStatus
from backend.app.rag.cleanup_and_migrate_vectors import build_cleanup_and_migration_plan
from backend.app.rag.pdf_ingestion import ReportChunk


class _FakePineconeRetriever:
    def __init__(self, vectors: dict[str, dict]) -> None:
        self.vectors = dict(vectors)
        self.deleted: list[str] = []
        self.updated: list[tuple[str, dict]] = []

    def fetch_vectors(self, vector_ids):
        return {vid: {"metadata": self.vectors[vid]} for vid in vector_ids if vid in self.vectors}

    def list_vector_ids(self, *, prefix=None):
        return list(self.vectors.keys())

    def delete_vectors(self, vector_ids):
        self.deleted.extend(vector_ids)
        for vid in vector_ids:
            self.vectors.pop(vid, None)

    def update_metadata(self, vector_id, set_metadata):
        self.updated.append((vector_id, dict(set_metadata)))
        if vector_id in self.vectors:
            self.vectors[vector_id].update(set_metadata)


class CleanupAndMigrationTests(unittest.TestCase):
    def test_dry_run_vs_apply_preserves_tcb_deletes_forecasts_and_retires_old_volcanoes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "registry.db"
            json_path = root / "document-registry.json"
            json_path.write_text(
                json.dumps(
                    {
                        "legacy": [
                            {
                                "source_url": "https://earthquake.phivolcs.dost.gov.ph/",
                                "content_hash": "old-json-hash",
                                "vector_ids": ["legacy:0", "legacy:1"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with DocumentRegistry(db_path) as registry:
                # 1. TCB PDF (should be preserved as historical + agency PAGASA)
                tcb_id = DocumentIdentity("tcb_1", "https://bagong.pagasa.dost.gov.ph", "TCB", "report")
                v_tcb = registry.register_document(tcb_id, "h-tcb")
                registry.complete_indexing(v_tcb.version_id, ["tcb_1:0"])

                # 2. Old local public weather forecast (should be deleted)
                pwf_id = DocumentIdentity("public_weather_forecast_1", "https://bagong.pagasa.dost.gov.ph", "public-weather-forecast", "report")
                v_pwf = registry.register_document(pwf_id, "h-pwf")
                registry.complete_indexing(v_pwf.version_id, ["pwf_1:0"])

                # 3. Two daily PHIVOLCS volcano bulletins for same route (older retired, newer kept)
                vol_old = DocumentIdentity(
                    "phivolcs_old",
                    "https://wovodat.phivolcs.dost.gov.ph/bulletin/activity-bvo?bid=15181&lang=en",
                    "PHIVOLCS",
                    "volcano bulletin",
                    "volcano",
                )
                v_vol_old = registry.register_document(vol_old, "h-vol-1")
                registry.complete_indexing(v_vol_old.version_id, ["vol_old:0"])

                vol_new = DocumentIdentity(
                    "phivolcs_new",
                    "https://wovodat.phivolcs.dost.gov.ph/bulletin/activity-bvo?bid=15193&lang=en",
                    "PHIVOLCS",
                    "volcano bulletin",
                    "volcano",
                )
                v_vol_new = registry.register_document(vol_new, "h-vol-2")
                registry.complete_indexing(v_vol_new.version_id, ["vol_new:0"])

                retriever = _FakePineconeRetriever(
                    {
                        "tcb_1:0": {"date": "05 August 2026"},
                        "pwf_1:0": {"date": "28 October 2026"},
                        "vol_old:0": {"bulletin_date": "23 November 2026"},
                        "vol_new:0": {"bulletin_date": "26 November 2026"},
                        "legacy:0": {},
                        "legacy:1": {},
                    }
                )

                dry_plan = build_cleanup_and_migration_plan(
                    registry,
                    retriever,
                    legacy_json_path=json_path,
                    inspect_pinecone=True,
                    apply=False,
                )
                self.assertTrue(dry_plan.dry_run)
                self.assertEqual(retriever.deleted, [])
                self.assertEqual(retriever.updated, [])
                self.assertEqual(
                    set(dry_plan.delete_vector_ids),
                    {"pwf_1:0", "legacy:0", "legacy:1"},
                )

                apply_plan = build_cleanup_and_migration_plan(
                    registry,
                    retriever,
                    legacy_json_path=json_path,
                    inspect_pinecone=True,
                    apply=True,
                )
                self.assertFalse(apply_plan.dry_run)
                self.assertNotIn("pwf_1:0", retriever.vectors)
                self.assertNotIn("legacy:0", retriever.vectors)
                self.assertIn("tcb_1:0", retriever.vectors)
                self.assertFalse(retriever.vectors["tcb_1:0"]["is_current"])
                self.assertEqual(retriever.vectors["tcb_1:0"]["temporal_scope"], "historical")
                self.assertEqual(retriever.vectors["tcb_1:0"]["agency"], "PAGASA")

                self.assertFalse(retriever.vectors["vol_old:0"]["is_current"])
                self.assertEqual(retriever.vectors["vol_old:0"]["temporal_scope"], "historical")
                self.assertTrue(retriever.vectors["vol_new:0"]["is_current"])
                self.assertEqual(retriever.vectors["vol_new:0"]["temporal_scope"], "volcano_bulletin")

                self.assertEqual(registry.get_version(v_tcb.version_id).status, VersionStatus.SUPERSEDED)
                self.assertTrue(registry.get_version(v_pwf.version_id).is_deleted)
                self.assertEqual(registry.get_version(v_vol_old.version_id).status, VersionStatus.SUPERSEDED)
                self.assertEqual(registry.get_version(v_vol_new.version_id).status, VersionStatus.INDEXED)


if __name__ == "__main__":
    unittest.main()

