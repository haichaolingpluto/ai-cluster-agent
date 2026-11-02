"""Real subprocess training plus adversarial, rehashed evidence mutations."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from ai_cluster_agent.training_capture import verify_capture
from ai_cluster_agent.trace_catalog import sha256
from ai_cluster_agent.job_workload import validate_template

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec('torch'), 'optional capture dependency torch missing')
class TrainingCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.root = Path(cls.tmp.name)
        cls.capture = cls.root/'capture'
        p = subprocess.run([sys.executable, str(ROOT/'scripts/capture-training.py'), 'cpu',
                            '--output', str(cls.capture), '--iterations', '2'],
                           capture_output=True, text=True, timeout=60)
        if p.returncode:
            raise AssertionError(p.stdout+p.stderr)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def setUp(self):
        self.base = self.root/self._testMethodName
        shutil.copytree(self.capture, self.base)
    def mutate(self, file, fn):
        path = self.base/file; value = json.loads(path.read_text()); fn(value)
        path.write_text(json.dumps(value))
        m = json.loads((self.base/'manifest.json').read_text()); m['artifacts'][file] = sha256(path)
        (self.base/'manifest.json').write_text(json.dumps(m))
    def test_actual_two_rank_training_and_collective(self):
        r = verify_capture(self.base)
        self.assertEqual(r['input_bytes_per_rank_per_collective'], 848)
        self.assertEqual(r['iterations'], 2)
        self.assertTrue(all(r['checks'].values()))
        self.assertFalse(r['gpu_template_bindable'])
    def test_bytes_cannot_be_fabricated_even_after_rehash(self):
        self.mutate('rank-0.json', lambda r:r['steps'][0]['communication'].update(bytes=9999))
        with self.assertRaisesRegex(ValueError, 'metadata/bytes'): verify_capture(self.base)
    def test_gradient_result_and_optimizer_are_checked(self):
        self.mutate('rank-0.json', lambda r:r['steps'][0]['parameters_after'].__setitem__(0, 123.0))
        with self.assertRaisesRegex(ValueError, 'SGD update'): verify_capture(self.base)
    def test_causal_event_order_not_just_digest(self):
        self.mutate('rank-0.json', lambda r:r['events'][2].update(depends_on=[]))
        with self.assertRaisesRegex(ValueError, 'causal event'): verify_capture(self.base)
    def test_gradient_mean_uses_both_rank_inputs(self):
        self.mutate('rank-0.json', lambda r:r['steps'][0]['local_gradient'].__setitem__(0, 123.0))
        with self.assertRaisesRegex(ValueError, 'rank gradient mean'): verify_capture(self.base)
    def test_profiler_backward_evidence_required(self):
        self.mutate('rank-0.compute.json', lambda r:r.update(traceEvents=[e for e in r['traceEvents'] if e.get('name') != 'aten::mse_loss_backward']))
        with self.assertRaisesRegex(ValueError,'operators missing'): verify_capture(self.base)
    def test_missing_source_and_tampered_artifact_refused(self):
        (self.base/'rank-0.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'digest mismatch'): verify_capture(self.base)
        m = json.loads((self.base/'manifest.json').read_text()); del m['artifacts']['training_capture.source.py']
        (self.base/'manifest.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'missing capture evidence'): verify_capture(self.base)
    def test_cpu_capture_cannot_claim_gpu_template(self):
        m = json.loads((self.base/'manifest.json').read_text()); m['gpu_template_bindable'] = True
        (self.base/'manifest.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'cannot be a GPU template'): verify_capture(self.base)
        with self.assertRaisesRegex(ValueError,'unsupported AI template'): validate_template(self.base/'manifest.json')


if __name__ == '__main__': unittest.main()
