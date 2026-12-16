"""Exercise the archived edge sweep without a GPU, NumPy or tensor dumps."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import flip_edge_report as edge


class EdgeReportTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((edge.DEFAULT / "summary.json").read_text())

    def test_local_extract_and_check_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "local"
            args = ["--output", str(out)]
            with (
                patch.object(edge, "DOC", root / "published.md"),
                patch.object(edge, "DEFAULT", root / "archive"),
                patch.object(edge, "extract", return_value=self.data) as extract,
            ):
                edge.main(["--extract", "capture", *args])
                edge.main(["--check", *args])
                extract.assert_called_once_with(Path("capture"))
                self.assertEqual(list(root.iterdir()), [out])
                self.assertEqual(
                    json.loads((out / "summary.json").read_text()), self.data
                )
                report = out / "report.md"
                self.assertIn("[saved summary](summary.json)", report.read_text())
                report.write_text("edited")
                with self.assertRaisesRegex(ValueError, "Stale edge report"):
                    edge.main(["--check", *args])
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    edge.main(["--extract", "capture", *args])
                self.assertEqual(report.read_text(), "edited")
                extract.assert_called_once()

    def test_schedule_and_repeats(self):
        self.data["rows"][-1]["replacement"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Schedule or repeat"):
            edge.render(self.data)

    def test_reuse_and_score_drift(self):
        trial = self.data["rows"][3]
        trial["cache_n"] = 1
        with self.assertRaisesRegex(ValueError, "Invalid request"):
            edge.render(self.data)
        trial["cache_n"] = 0
        trial["raw"][0] += 0.1
        with self.assertRaisesRegex(ValueError, "Inconsistent scores"):
            edge.render(self.data)

    def test_impossible_routing_count(self):
        logits = self.data["layers"][2]["ffn_moe_logits"]
        logits["route"]["changed"] = logits["rows"] + 1
        with self.assertRaisesRegex(ValueError, "Invalid routing count"):
            edge.render(self.data)
