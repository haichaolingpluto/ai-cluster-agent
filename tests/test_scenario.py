import copy
import json
from pathlib import Path
import tempfile
import unittest
from ai_cluster_agent.cli import ROOT,DEFAULT_CONFIG
from ai_cluster_agent.scenario import normalize

class ScenarioTests(unittest.TestCase):
    def setUp(self):
        self.scenario=json.loads((ROOT/'configs/runtime-demo.json').read_text())
        self.scenario['cluster_config']=str(DEFAULT_CONFIG)
    def evaluate(self, change=None):
        if change: change(self.scenario)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'scenario.json';path.write_text(json.dumps(self.scenario))
            return normalize(path)[1]
    def test_valid_gang_and_dag(self):
        c=self.evaluate();self.assertEqual(c['used_gpus'],['gpu-0','gpu-1']);self.assertEqual(len(c['jobs']),3)
    def test_cycle(self):
        with self.assertRaisesRegex(ValueError,'cycle'):
            self.evaluate(lambda c:c['jobs'][0]['stages'][0].update(depends_on=['finalize']))
    def test_missing_dependency(self):
        with self.assertRaisesRegex(ValueError,'dependency'):
            self.evaluate(lambda c:c['jobs'][0]['stages'][0].update(depends_on=['missing']))
    def test_duplicate_gpu_in_group(self):
        with self.assertRaisesRegex(ValueError,'unique'):
            self.evaluate(lambda c:c['jobs'][2]['stages'][0].update(gpu_groups=[['gpu-0','gpu-0']]))
    def test_impossible_vram(self):
        with self.assertRaisesRegex(ValueError,'VRAM'):
            self.evaluate(lambda c:c['jobs'][1]['stages'][0].update(vram_bytes_per_gpu=131073))
    def test_impossible_gang_cpu(self):
        with self.assertRaisesRegex(ValueError,'host resources'):
            self.evaluate(lambda c:c['jobs'][2]['stages'][0].update(cpu_cores_per_gpu=3))
    def test_data_placement_mismatch(self):
        with self.assertRaisesRegex(ValueError,'input delivery'):
            self.evaluate(lambda c:c['jobs'][0]['stages'][2].update(gpu_groups=[['gpu-1']]))
    def test_unknown_parameter_is_not_ignored(self):
        with self.assertRaisesRegex(ValueError,'unknown fields'):
            self.evaluate(lambda c:c['jobs'][0]['stages'][0].update(cpu_core=9))
    def test_unreachable_flow(self):
        with self.assertRaisesRegex(ValueError,'connected'):
            self.evaluate(lambda c:c['network']['links'].pop())
    def test_compatible_trace_profiles_required(self):
        with self.assertRaisesRegex(ValueError,'profile incompatibility|native trace/profile mismatch'):
            self.evaluate(lambda c:c['traces']['l1_bw'].update(profiles=['a100']))
    def test_boolean_is_not_a_time(self):
        with self.assertRaises(ValueError):
            self.evaluate(lambda c:c['jobs'][0].update(arrival_ps=True))
    def test_zero_duration_cpu_is_valid(self):
        c=self.evaluate(lambda c:c['jobs'][0]['stages'][0].update(duration_ps=0));self.assertEqual(c['jobs'][0]['stages'][0]['duration_ps'],0)
    def test_network_cannot_read_unfinished_gpu_stage(self):
        with self.assertRaisesRegex(ValueError,'direct GPU dependency'):
            self.evaluate(lambda c:c['jobs'][0]['stages'][3].update(depends_on=[]))
