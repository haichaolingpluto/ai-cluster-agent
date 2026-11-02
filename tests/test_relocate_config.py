import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RelocateConfigTests(unittest.TestCase):
    def test_rewrites_nested_paths_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.json"
            output = root / "out.json"
            original = {
                "paths": {
                    "ns3_root": "/home/a/ns3/repos/ns-3-allinone/ns-3.37",
                    "gpu_binary": "/home/a/accel-sim-framework/gpu-simulator/bin/release/a.out",
                    "cuda_root": "/usr/local/cuda-12.2",
                    "project": "/home/a/projects/ai-cluster-agent/configs/local.json",
                },
                "gpu_profiles": [{"trace": "/home/a/accel-sim-framework/gpu-simulator/x"}],
            }
            source.write_text(json.dumps(original))
            subprocess.run([
                sys.executable, str(ROOT / "scripts/relocate-config.py"),
                "--source", str(source), "--output", str(output),
                "--project-root", "/home/user/projects/ai-cluster-agent",
                "--ns3-root", "/home/user/third_party/ns-3.37",
                "--accel-root", "/home/user/third_party/gpu-simulator",
                "--cuda-root", "/usr/local/cuda-12.6",
            ], check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(source.read_text()), original)
            moved = json.loads(output.read_text())
            self.assertEqual(moved["paths"]["ns3_root"], "/home/user/third_party/ns-3.37")
            self.assertTrue(moved["paths"]["gpu_binary"].startswith("/home/user/third_party/gpu-simulator/"))
            self.assertEqual(moved["paths"]["cuda_root"], "/usr/local/cuda-12.6")
            self.assertEqual(moved["gpu_profiles"][0]["trace"], "/home/user/third_party/gpu-simulator/x")


if __name__ == "__main__":
    unittest.main()
