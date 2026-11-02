import json
from pathlib import Path
import tempfile
import unittest
from ai_cluster_agent.synthetic_training_template import build_synthetic_template, instruction_count
from ai_cluster_agent.job_workload import import_jobs, validate_template


class SyntheticTrainingTemplateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.kernel=self.root/'kernel.traceg';self.kernel.write_text('-kernel name = bpnn_fixture\n-binary version = 70\n#BEGIN_TB\n0000 ffffffff 1 R1 IMAD 2 R255 R255 0\n')
        self.commands=self.root/'kernelslist.g';self.commands.write_text('kernel.traceg\n')
        self.source=self.root/'source.cu';self.source.write_text('// bpnn_fixture: explicit unit-test fixture, not a captured training program\n')
        self.out=self.root/'asset'
    def tearDown(self):self.tmp.cleanup()
    def build(self):return build_synthetic_template(self.commands,self.source,self.out)
    def test_header_only_not_accepted(self):
        self.kernel.write_text('-kernel name = bpnn_fixture\n-binary version = 70\n')
        with self.assertRaisesRegex(ValueError,'instruction records'):self.build()
        self.assertFalse(self.out.exists())
    def test_unrelated_kernel_cannot_be_relabeled(self):
        self.kernel.write_text(self.kernel.read_text().replace('bpnn_fixture','l1_bw'))
        with self.assertRaisesRegex(ValueError,'cannot be relabeled'):self.build()
        self.assertFalse(self.out.exists())
    def test_only_synthetic_binding_and_no_overwrite(self):
        self.build();t=validate_template(self.out/'template.json')
        self.assertEqual(t['status'],'synthetic')
        m=import_jobs(self.out/'fixture-data',self.out/'fixture-audit',self.root/'bound',source_kind='synthetic_fixture',workload=t['workload'],single_role='SyntheticWorker',gpu_counts=(2,),template_files=[self.out/'template.json'],require_template=True)
        self.assertEqual(m['counts']['binding_status'],{'synthetic_template':1})
        with self.assertRaisesRegex(ValueError,'exists'):self.build()
    def test_cannot_promote_to_verified_or_modify_trace(self):
        self.build();p=self.out/'template.json';t=json.loads(p.read_text());t['status']='verified';p.write_text(json.dumps(t))
        with self.assertRaisesRegex(ValueError,'provenance/status'):validate_template(p)
        t['status']='synthetic';p.write_text(json.dumps(t));self.kernel.write_text(self.kernel.read_text()+'changed\n')
        with self.assertRaisesRegex(ValueError,'digest or architecture'):validate_template(p)
    def test_complete_request_mismatch_stays_unbound(self):
        self.build();p=self.out/'template.json';t=json.loads(p.read_text());t['resources_by_role']['SyntheticWorker']['cpu_cores_per_instance']='2';p.write_text(json.dumps(t))
        m=import_jobs(self.out/'fixture-data',self.out/'fixture-audit',self.root/'unbound',source_kind='synthetic_fixture',workload=t['workload'],single_role='SyntheticWorker',gpu_counts=(2,),template_files=[p])
        self.assertEqual(m['counts']['binding_status'],{'unbound':1})


if __name__=='__main__':unittest.main()
