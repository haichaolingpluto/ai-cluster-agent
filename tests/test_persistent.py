import json
from pathlib import Path
import tempfile
import unittest
from ai_cluster_agent.cli import ROOT,DEFAULT_CONFIG
from ai_cluster_agent.scenario import normalize

class PersistentPreflightTests(unittest.TestCase):
    def setUp(self):
        self.scenario=json.loads((ROOT/'configs/runtime-demo.json').read_text());self.scenario['cluster_config']=str(DEFAULT_CONFIG)
        self.scenario['jobs']=[self.scenario['jobs'][1]]
        self.scenario['jobs'][0]['lease']={'gpu_group':['gpu-0'],'vram_bytes_per_gpu':65536,'ram_bytes_per_gpu':65536,'cpu_cores_per_gpu':0}
    def check(self):
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/'case.json';f.write_text(json.dumps(self.scenario));return normalize(f)[1]
    def test_lease_not_double_charged(self):
        v=self.check();self.assertEqual(v['jobs'][0]['lease']['vram_bytes_per_gpu'],65536)
    def test_lease_vram_covers_stage(self):
        self.scenario['jobs'][0]['lease']['vram_bytes_per_gpu']=32768
        with self.assertRaisesRegex(ValueError,'coverage'):self.check()
    def test_lease_group_must_match(self):
        self.scenario['jobs'][0]['lease']['gpu_group']=['gpu-1']
        with self.assertRaisesRegex(ValueError,'fixed job lease'):self.check()
    def test_persistent_host_ram_plus_stage(self):
        self.scenario['jobs'][0]['lease']['ram_bytes_per_gpu']=1048576
        with self.assertRaisesRegex(ValueError,'host resources'):self.check()
    def test_persistent_cpu_plus_cpu_stage(self):
        self.scenario['jobs'][0]['lease']['cpu_cores_per_gpu']=2
        self.scenario['jobs'][0]['stages']=[{'id':'cpu','kind':'cpu','node':'worker-0','cpu_cores':1,'duration_ps':100}]
        with self.assertRaisesRegex(ValueError,'CPU stage exceeds'):self.check()
    def test_native_mismatch_is_explicit(self):
        self.scenario['traces']['l1_bw']['profiles']=['v100','a100']
        with self.assertRaisesRegex(ValueError,'native trace/profile mismatch'):self.check()
    def test_portability_not_hardware_accuracy(self):
        self.scenario['traces']['l1_bw'].update(profiles=['v100','a100'],portability_experiment=True)
        v=self.check()['trace_inputs']['l1_bw'];self.assertEqual(v['validation_mode'],'cross_isa_portability');self.assertFalse(v['hardware_accuracy_validated'])
