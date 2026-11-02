import json
from pathlib import Path
import tempfile
import unittest
from ai_cluster_agent.cli import ROOT
from ai_cluster_agent.workload import import_pai,compile_records
from ai_cluster_agent.trace_catalog import sha256

class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.base=Path(self.tmp.name);self.data=self.base/'import'
        self.manifest=import_pai(ROOT/'workloads/fixtures/pai_task_synthetic.csv',self.data,'synthetic_fixture',ROOT/'workloads/fixtures/pai_job_synthetic.csv')
        self.template=ROOT/'configs/workload-template.json'
    def tearDown(self):self.tmp.cleanup()
    def test_units_and_source_selection(self):
        self.assertEqual(self.manifest['counts']['accepted'],2);self.assertEqual(self.manifest['counts']['rejected'],2)
        r=json.loads((self.data/'records.jsonl').read_text().splitlines()[0]);self.assertEqual(r['arrival_s'],'99')
        self.assertEqual(r['requests']['gpu_fraction_per_instance'],'1');self.assertEqual(r['requests']['cpu_cores_per_instance'],'1')
        self.assertEqual(r['requests']['host_memory_per_instance']['unit'],'GB')
        self.assertNotIn('observed_task_duration_s',r);self.assertNotIn('original_gpu_type',r['requests'])
    def test_labels_cannot_change_simulated_work(self):
        a=compile_records(self.data,self.template,self.base/'a.json',time_scale='0.001')
        labels=[json.loads(line) for line in (self.data/'labels.offline.jsonl').read_text().splitlines()]
        for l in labels:l['observed_task_duration_s']='99999999'
        (self.data/'labels.offline.jsonl').write_text('\n'.join(json.dumps(l) for l in labels)+'\n')
        m=json.loads((self.data/'manifest.json').read_text());m['offline_labels_sha256']=sha256(self.data/'labels.offline.jsonl');(self.data/'manifest.json').write_text(json.dumps(m))
        b=compile_records(self.data,self.template,self.base/'b.json',time_scale='0.001')
        self.assertEqual(a['jobs'],b['jobs']);self.assertFalse(a['provenance']['duration_labels_used_for_simulation'])
    def test_byte_convention_is_explicit(self):
        a=compile_records(self.data,self.template,self.base/'a.json')
        self.assertEqual(a['jobs'][0]['lease']['ram_bytes_per_gpu'],1000000)
        second=self.base/'gib';import_pai(ROOT/'workloads/fixtures/pai_task_synthetic.csv',second,'synthetic_fixture',ROOT/'workloads/fixtures/pai_job_synthetic.csv',memory_unit='GiB')
        b=compile_records(second,self.template,self.base/'b.json')
        self.assertEqual(b['jobs'][0]['lease']['ram_bytes_per_gpu'],1073742)
    def test_modified_records_rejected(self):
        with (self.data/'records.jsonl').open('a') as f:f.write('{}\n')
        with self.assertRaisesRegex(ValueError,'digest mismatch'):compile_records(self.data,self.template,self.base/'a.json')
    def test_missing_rank_template_is_not_clipped(self):
        r=[json.loads(x) for x in (self.data/'records.jsonl').read_text().splitlines()];r[0]['requests']['gpu_fraction_per_instance']='8'
        (self.data/'records.jsonl').write_text('\n'.join(json.dumps(x) for x in r)+'\n')
        m=json.loads((self.data/'manifest.json').read_text());m['records_sha256']=sha256(self.data/'records.jsonl');(self.data/'manifest.json').write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'no explicit template'):compile_records(self.data,self.template,self.base/'a.json')
    def test_task_launch_fallback_labelled(self):
        third=self.base/'without-job';import_pai(ROOT/'workloads/fixtures/pai_task_synthetic.csv',third,'synthetic_fixture')
        r=json.loads((third/'records.jsonl').read_text().splitlines()[0]);self.assertEqual(r['arrival_semantics'],'task_launch_not_job_submission')
    def test_headerless_public_schema(self):
        task=self.base/'task.csv';job=self.base/'job.csv'
        task.write_text('\n'.join((ROOT/'workloads/fixtures/pai_task_synthetic.csv').read_text().splitlines()[1:])+'\n')
        job.write_text('\n'.join((ROOT/'workloads/fixtures/pai_job_synthetic.csv').read_text().splitlines()[1:])+'\n')
        m=import_pai(task,self.base/'headerless','synthetic_fixture',job,headerless=True)
        self.assertEqual(m['counts']['accepted'],2)
    def test_missing_submission_is_recorded_not_invented(self):
        rows=(ROOT/'workloads/fixtures/pai_job_synthetic.csv').read_text().splitlines()
        row=rows[1].split(',');row[4]='';rows[1]=','.join(row)
        job=self.base/'missing-submission.csv';job.write_text('\n'.join(rows)+'\n')
        m=import_pai(ROOT/'workloads/fixtures/pai_task_synthetic.csv',self.base/'missing','synthetic_fixture',job)
        self.assertEqual(m['source']['job_index_skipped_invalid_submission'],1)
        self.assertEqual(m['counts']['reasons']['job_submission_missing'],1)
