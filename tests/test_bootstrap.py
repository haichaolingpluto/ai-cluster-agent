import copy
import json
from pathlib import Path
import tempfile
import unittest
from ai_cluster_agent.cli import DEFAULT_CONFIG, load_config, gpu_command, simulator_env

class BootstrapTests(unittest.TestCase):
    def reject(self, change):
        c = json.loads(DEFAULT_CONFIG.read_text())
        change(c)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bad.json'
            path.write_text(json.dumps(c))
            with self.assertRaises(ValueError):
                load_config(path)

    def test_port_conflict_is_rejected(self):
        self.reject(lambda c: c['nodes'][1]['gpus'][0].update(port=5555))

    def test_unknown_hardware_is_rejected(self):
        self.reject(lambda c: c['nodes'][0]['gpus'][0].update(profile='unknown'))

    def test_nonpositive_cpu_is_rejected(self):
        self.reject(lambda c: c['nodes'][0].update(cpu_cores=0))

    def test_invalid_port_is_rejected(self):
        self.reject(lambda c: c['nodes'][0]['gpus'][0].update(port=1))

if __name__ == '__main__':
    unittest.main()
