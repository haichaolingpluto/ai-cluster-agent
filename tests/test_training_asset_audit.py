import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TrainingAssetAuditTests(unittest.TestCase):
    def test_source_only_and_single_trace_are_not_bindable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mlperf" / "training").mkdir(parents=True)
            (root / "mlperf" / "training" / "training_mlperf_bert").write_text("source entry\n")
            traces = root / "app" / "traces"
            traces.mkdir(parents=True)
            (traces / "kernelslist.g").write_text("kernel-1.traceg\n")
            (traces / "kernel-1.traceg").write_text("-binary version = 70\ninst\n")
            output = root / "report.json"
            subprocess.run([
                sys.executable, str(ROOT / "scripts/audit-training-assets.py"),
                "--root", str(root), "--output", str(output)
            ], check=True, capture_output=True, text=True)
            report = json.loads(output.read_text())
            self.assertEqual(report["summary"]["commandlist_count"], 1)
            self.assertEqual(report["summary"]["rank_marked_commandlist_count"], 0)
            self.assertFalse(report["summary"]["rank_level_training_sass_found"])
            self.assertFalse(report["summary"]["bindable_ai_template_found"])
            self.assertTrue(any(x["kind"] == "mlperf_training_source_only"
                                for x in report["source_candidates"]))


if __name__ == "__main__":
    unittest.main()
