"""Adversarial source fixtures for scientific cohort semantics."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class DataAuditTests(unittest.TestCase):
    def test_missing_fractional_duplicate_and_unmatched_instances(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary); data=base/'data';data.mkdir()
            jobs=[(name,name+'id','u','Terminated',1,20)
                  for name in ['good','short','fraction','missing','dup','serial','crowded']]
            jobs.append(jobs[4])
            tasks=[(name,'worker',2,'Terminated',2,15,100,1,gpu,'V100')
                   for name,gpu in [('good',100),('short',100),('fraction',50),('missing',''),('dup',100),('serial',100),('crowded',100)]]
            tasks[-1]=('crowded','worker',3,'Terminated',2,15,100,1,100,'V100')
            instances=[]
            for name,count in [('good',2),('short',1),('serial',2),('crowded',3)]:
                for i in range(count):
                    start,end=(2,10) if name!='serial' else ((2,3) if i==0 else (5,6))
                    instances.append((name,'worker',f'i{i}',f'w{i}',name+'id','Terminated',start,end,'m0' if name=='crowded' else 'm'+str(i)))
            tables={'pai_job_table':jobs,'pai_task_table':tasks,
                    'pai_group_tag_table':[(j[1],'u','','g','bert') for j in jobs[:7]],
                    'pai_machine_spec':[('m0','V100',8,32,2),('m1','V100',8,32,2)],
                    'pai_instance_table':instances}
            manifest=[]
            for name,rows in tables.items():
                path=data/(name+'.csv')
                with path.open('w',newline='') as f:csv.writer(f).writerows(rows)
                manifest.append({'csv':str(path),'csv_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'verified':True})
            (data/'download-manifest.json').write_text(json.dumps({'tables':manifest}))
            script=Path(__file__).resolve().parents[1]/'scripts/audit-pai-suitability.py'
            subprocess.run([sys.executable,str(script),'--data',str(data),'--output',str(base/'result')],check=True,capture_output=True,timeout=30)
            result=json.loads((base/'result/summary.json').read_text())
            self.assertEqual(result['counts']['duplicate_job_name_groups'],1)
            self.assertEqual(result['quality']['task']['missing_or_nonfinite_gpu'],1)
            self.assertEqual(result['funnel']['two_to_sixteen_gpus'],4)
            self.assertEqual(result['instance_audit']['structurally_verified_jobs'],1)
            self.assertEqual(result['instance_audit']['candidate_jobs_with_issue']['declared_observed_instance_count_mismatch'],1)
            self.assertEqual(result['instance_audit']['candidate_jobs_with_issue']['no_positive_common_gpu_lifetime'],1)
            self.assertEqual(result['instance_audit']['candidate_jobs_with_issue']['overlapping_job_gpu_demand_exceeds_host_capacity'],1)
            with (base/'result/structural_candidates.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([r['job_name'] for r in rows],['good'])
            self.assertNotIn('end',rows[0]);self.assertNotIn('historical_wait_s',rows[0])


if __name__=='__main__':unittest.main()
