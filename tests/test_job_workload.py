"""Adversarial job hierarchy, label isolation and template contract checks."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from ai_cluster_agent.job_workload import import_jobs, validate_template
from ai_cluster_agent.trace_catalog import sha256


class JobWorkloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.data = self.root/'data'; self.data.mkdir(); self.audit = self.root/'audit'; self.audit.mkdir()
        self.rows = {
            'pai_job_table': [['j', 'jid', 'u', 'Terminated', '1', '20']],
            'pai_task_table': [['j', 'worker', '2', 'Terminated', '2', '19', '100', '1', '100', 'V100'],
                               ['j', 'ps', '1', 'Terminated', '2', '19', '200', '2', '0', 'CPU']],
            'pai_group_tag_table': [['jid', 'u', '', 'g', 'bert']],
            'pai_instance_table': [['j', 'worker', 'i0', 'w0', 'jid', 'Terminated', '2', '19', 'm0'],
                                   ['j', 'worker', 'i1', 'w1', 'jid', 'Terminated', '2', '19', 'm1'],
                                   ['j', 'ps', 'i2', 'w2', 'jid', 'Terminated', '2', '19', 'm0']]}
        self.candidate = ['j', 'jid', '1.0', '2.0', '2.0', 'worker;ps', '', 'bert', 'g']
        self.write_sources()
    def tearDown(self): self.tmp.cleanup()
    def write_sources(self):
        for key, rows in self.rows.items():
            with (self.data/(key+'.csv')).open('w', newline='') as f: csv.writer(f).writerows(rows)
        summary = {'schema_version':1, 'sources': {k: {'sha256': sha256(self.data/(k+'.csv'))} for k in self.rows},
                   'instance_audit': {'structurally_verified_jobs': 1}}
        (self.audit/'summary.json').write_text(json.dumps(summary))
        with (self.audit/'structural_candidates.csv').open('w', newline='') as f:
            csv.writer(f).writerows([['job_name','job_id','arrival','total_gpu','gpu_instances','roles','required_type','workload','group_id'], self.candidate])
    def run_import(self, name='result', **kwargs):
        return import_jobs(self.data, self.audit, self.root/name, source_kind='synthetic_fixture', single_role='', **kwargs)
    def record(self, name='result'):
        return json.loads((self.root/name/'records.jsonl').read_text())
    def test_multi_role_is_one_job_preserves_raw_and_logical_instances(self):
        m = self.run_import(); r = self.record()
        self.assertEqual(m['counts']['accepted'], 1)
        self.assertEqual([x['role'] for x in r['roles']], ['ps', 'worker'])
        self.assertEqual(r['roles'][1]['raw_requests']['plan_gpu'], '100')
        self.assertEqual(r['roles'][1]['instances'], [{'logical_index':0}, {'logical_index':1}])
        self.assertEqual(r['template_binding']['status'], 'unbound')
        labels = json.loads((self.root/'result/labels.offline.jsonl').read_text())
        self.assertEqual(len(labels['observed_instances']), 3)
    def test_fractional_missing_and_nonfinite_gpu_reject_whole_job(self):
        for n, value in enumerate(['50', '', 'nan', '-100']):
            self.rows['pai_task_table'][0][8] = value; self.write_sources()
            m = self.run_import('bad'+str(n))
            self.assertEqual(m['counts']['accepted'], 0)
            self.assertEqual(m['counts']['rejected'], 1)
    def test_future_labels_cannot_change_online_records(self):
        self.run_import('a'); a = (self.root/'a/records.jsonl').read_bytes()
        self.rows['pai_job_table'][0][3] = 'Failed'; self.rows['pai_job_table'][0][5] = '999999'
        for r in self.rows['pai_task_table']:
            r[3:6] = ['Failed', '9999', '999999']; r[9] = 'T4'
        for r in self.rows['pai_instance_table']:
            r[5:] = ['Failed', '9999', '999999', 'future-host']
        self.write_sources(); self.run_import('b')
        self.assertEqual(a, (self.root/'b/records.jsonl').read_bytes())
        r = self.record('b')
        self.assertNotIn('status', r)
        self.assertNotIn('status', json.dumps(r['roles']))
        for field in ['end_time', 'start_time', 'assigned_type', 'machine', 'worker_name']:
            self.assertNotIn('"'+field+'"', json.dumps(r))
    def test_repeat_byte_determinism_and_no_overwrite(self):
        self.run_import('a'); self.run_import('b')
        for name in ['records.jsonl','labels.offline.jsonl','manifest.json','rejections.json']:
            self.assertEqual((self.root/'a'/name).read_bytes(), (self.root/'b'/name).read_bytes())
        with self.assertRaisesRegex(ValueError, 'exists'): self.run_import('a')
    def test_no_template_strict_rejection_and_invalid_source_hash(self):
        m = self.run_import(require_template=True)
        self.assertEqual(m['counts']['reasons']['no_compatible_template'], 1)
        (self.data/'pai_task_table.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'digest mismatch'): self.run_import('bad')
        self.assertFalse((self.root/'bad').exists())
    def test_instance_count_and_role_mismatch(self):
        self.rows['pai_instance_table'].pop(); self.write_sources()
        m = self.run_import()
        self.assertEqual(m['counts']['reasons']['instance_count_or_identity_mismatch'],1)
    def make_template(self):
        kernel = self.root/'kernel.trace'; kernel.write_text('-binary version = 70\n')
        commands = self.root/'kernelslist.g'; commands.write_text('kernel.trace\n')
        evidence = self.root/'synthetic-source.txt'; evidence.write_text('Explicit test fixture; not BERT or production training.\n')
        self.run_import('requests')
        resources = {r['role']: r['requests'] for r in self.record('requests')['roles']}
        t = {'schema_version':1, 'kind':'ai_job_template', 'status':'synthetic', 'workload':'bert',
             'description':'Explicit synthetic contract for testing only; not a BERT trace', 'rank_count':2, 'required_gpu_type':None,
             'source':{'kind':'explicit_synthetic', 'description':'synthetic test fixture',
                       'artifacts':[{'path':evidence.name, 'sha256':sha256(evidence)}]},
             'rank_mapping':[{'rank':i,'role':'worker','instance':i,'gpu_slot':0} for i in range(2)],
             'resources_by_role':resources,
             'stages':[{'id':'compute','kind':'compute','ranks':[0,1],'depends_on':[],
                        'trace':{'path':commands.name,'sha256':sha256(commands),
                                 'kernels':[{'sha256':sha256(kernel),'binary_version':70}],
                                 'hardware':{'binary_versions':[70], 'capture_gpu':'synthetic-fixture', 'model_profile':'test'}}},
                       {'id':'collective','kind':'communication','ranks':[0,1], 'depends_on':['compute'],
                        'operation':'allreduce','bytes':128,'byte_semantics':'input_bytes_per_rank'}]}
        p = self.root/'template.json'; p.write_text(json.dumps(t)); return p,t
    def test_synthetic_binding_and_exact_resources(self):
        p,t = self.make_template(); validate_template(p)
        m = self.run_import(template_files=[p]); self.assertEqual(m['counts']['binding_status'], {'synthetic_template':1})
        t['resources_by_role']['worker']['cpu_cores_per_instance'] = '2'
        p.write_text(json.dumps(t)); m = self.run_import('mismatch', template_files=[p])
        self.assertEqual(m['counts']['binding_status'], {'unbound':1})
    def test_numeric_equivalence_does_not_change_requests(self):
        p,t = self.make_template()
        t['resources_by_role']['worker']['instances'] = '2.0'
        t['resources_by_role']['worker']['gpu_per_instance'] = '1.00'
        t['resources_by_role']['worker']['cpu_cores_per_instance'] = '1.000'
        p.write_text(json.dumps(t))
        m = self.run_import(template_files=[p])
        self.assertEqual(m['counts']['binding_status'], {'synthetic_template':1})
        self.assertEqual(self.record()['roles'][1]['requests']['cpu_cores_per_instance'], '1')

    def test_dag_rank_bytes_architecture_and_digest_checks(self):
        p,t = self.make_template()
        mutations = [lambda x:x['stages'][0]['depends_on'].append('collective'),
                     lambda x:x['rank_mapping'][1].update(rank=0),
                     lambda x:x['stages'][1].update(bytes=0),
                     lambda x:x['stages'][0]['trace']['hardware'].update(binary_versions=[80]),
                     lambda x:x['stages'][0]['trace']['kernels'][0].update(sha256='0'*64),
                     lambda x:x.update(status='verified')]
        for mutate in mutations:
            value = json.loads(json.dumps(t)); mutate(value); p.write_text(json.dumps(value))
            with self.assertRaises(ValueError): validate_template(p)
    def test_verified_contract_requires_matching_external_evidence(self):
        p,t = self.make_template()
        t['status'] = 'verified'; t['source']['kind'] = 'training_capture'
        evidence = self.root/'verification.json'
        report = {'workload':'bert','rank_count':2,
                  'stages_sha256':hashlib.sha256(json.dumps(t['stages'],sort_keys=True).encode()).hexdigest(),
                  'checks':{'trace_workload_match':True,'rank_mapping':True,'communication_dependencies':True}}
        evidence.write_text(json.dumps(report))
        t['verification'] = {'path':evidence.name,'sha256':sha256(evidence)}
        p.write_text(json.dumps(t)); validate_template(p)
        # Fixture report is a trust-boundary test, not a real training validation.
        report['workload'] = 'wrong'; evidence.write_text(json.dumps(report))
        t['verification']['sha256'] = sha256(evidence); p.write_text(json.dumps(t))
        with self.assertRaisesRegex(ValueError,'evidence mismatch'): validate_template(p)

    def test_communication_needs_compute_for_each_participant(self):
        p,t = self.make_template(); t['stages'][0]['ranks'] = [0]
        p.write_text(json.dumps(t))
        with self.assertRaisesRegex(ValueError,'causal compute'): validate_template(p)

    def test_legacy_compiler_rejects_job_candidates(self):
        from ai_cluster_agent.workload import compile_records
        self.run_import()
        with self.assertRaisesRegex(ValueError,'legacy microbenchmark compiler'):
            compile_records(self.root/'result', self.root/'unused.json', self.root/'scenario.json')
        self.assertFalse((self.root/'scenario.json').exists())

    def test_legacy_microbenchmark_not_accepted_as_ai_template(self):
        p = self.root/'legacy.json'; p.write_text(json.dumps({'schema_version':1,'kind':'synthetic_microbenchmark_template'}))
        with self.assertRaisesRegex(ValueError,'legacy proxies'): validate_template(p)


if __name__ == '__main__': unittest.main()
