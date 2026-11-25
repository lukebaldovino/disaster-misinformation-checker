import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from models.claims import EvidenceItem
from services.llm import _build_prompt, _to_evidence_item, assess_claim


class LiveEvidencePromptTests(unittest.TestCase):
    def test_prompt_distinguishes_indexed_and_live_evidence(self) -> None:
        indexed = _to_evidence_item(
            {
                "score": 0.8,
                "metadata": {
                    "text": "Indexed bulletin content.",
                    "source": "PAGASA",
                    "title": "Indexed advisory",
                },
            }
        )
        live = EvidenceItem(
            text="Search result snippet content.",
            source="example.com",
            title="Live report",
            url="https://example.com/report",
            source_type="live_web",
        )

        prompt = _build_prompt("A disaster claim", [indexed, live])

        self.assertEqual(indexed.source_type, "indexed")
        self.assertIn("Evidence type: Indexed document", prompt)
        self.assertIn(
            "Evidence type: Live web search result (snippet; not independently verified)",
            prompt,
        )
        self.assertIn("Search result snippet content.", prompt)
        self.assertEqual(live.model_dump(by_alias=True)["sourceType"], "live_web")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"})
    @patch("services.llm.genai.Client")
    def test_assessment_sends_live_evidence_to_gemini(self, client_class) -> None:
        live = EvidenceItem(
            text="Live search content.",
            title="Live report",
            url="https://example.com/report",
            source_type="live_web",
        )
        client_class.return_value.models.generate_content.return_value = (
            SimpleNamespace(
                text=json.dumps(
                    {
                        "verdict": "SUPPORTED",
                        "explanation": "The live evidence supports the claim.",
                    }
                )
            )
        )

        assessment = assess_claim("Test claim", [], live_evidence=[live])

        self.assertEqual(assessment.evidence, [live])
        request_contents = (
            client_class.return_value.models.generate_content.call_args.kwargs[
                "contents"
            ]
        )
        self.assertIn("Live web search result", request_contents)
        self.assertIn("Live search content.", request_contents)


if __name__ == "__main__":
    unittest.main()
