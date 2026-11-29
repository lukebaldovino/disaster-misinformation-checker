import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from services.thumbnail_classifier import classify_thumbnail_category


class ThumbnailClassifierTests(unittest.TestCase):
    def test_classifies_all_supported_disaster_categories(self) -> None:
        cases = [
            ("PHIVOLCS reported a magnitude 6.2 earthquake in Davao.", "Earthquake"),
            ("May lindol daw sa Batangas kaninang umaga.", "Earthquake"),
            ("Signal No. 3 raised in Albay due to Super Typhoon.", "Typhoon / Tropical Cyclone"),
            ("May bagyong papasok sa PAR ayon sa PAGASA.", "Typhoon / Tropical Cyclone"),
            ("Severe flash flood reported along Marikina River.", "Flood / Heavy Rainfall"),
            ("Orange rainfall warning hoisted over Metro Manila.", "Flood / Heavy Rainfall"),
            ("Taal Volcano is now under Alert Level 3 with ashfall.", "Volcano"),
            ("Mayon Volcano nagbuga ng lahar.", "Volcano"),
            ("Tsunami warning issued after offshore tremor.", "Tsunami"),
            ("Landslide blocks national highway in Benguet.", "Landslide"),
            ("May pagguho ng lupa sa bundok.", "Landslide"),
            ("NDRRMC issued an emergency preparedness bulletin today.", "Other / General Disaster"),
        ]
        for claim, expected in cases:
            with self.subTest(claim=claim):
                self.assertEqual(classify_thumbnail_category(claim), expected)

    def test_uses_summary_only_as_fallback_when_claim_is_generic(self) -> None:
        self.assertEqual(
            classify_thumbnail_category(
                "NDRRMC issued a public advisory today.",
                "The bulletin warns of possible flooding in low-lying areas.",
            ),
            "Flood / Heavy Rainfall",
        )
        self.assertEqual(
            classify_thumbnail_category(
                "Signal No. 2 raised over Batangas.",
                "No earthquake or volcanic activity was reported.",
            ),
            "Typhoon / Tropical Cyclone",
        )


if __name__ == "__main__":
    unittest.main()
