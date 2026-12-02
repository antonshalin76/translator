from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TranslatorUiCompactLayoutTests(unittest.TestCase):
    def test_direction_panels_expose_gemini_controls_without_obsolete_fields(self) -> None:
        source = (ROOT / "apps/translator-ui/src/main.ts").read_text()

        for removed in (
            'detail("Канал"',
            'detail("Режим"',
            'detail("Latency p50"',
            'detail("Latency p95 first"',
            'detail("Latency p95 last"',
            'detail("Degradation"',
            'detail("Голос"',
            'labeledControl("Mode"',
            'labeledControl("Voice"',
            "Cloud opt-in",
            "providerControl",
            "Task 7 latency debt",
        ):
            self.assertNotIn(removed, source)

        self.assertIn('labeledControl("Target", targetSelect)', source)
        self.assertIn("echoToggle(direction)", source)
        self.assertIn("Google Cloud", source)


if __name__ == "__main__":
    unittest.main()
