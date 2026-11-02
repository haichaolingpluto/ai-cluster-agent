#!/usr/bin/env python3
"""Reproducible follow-up queries; no changes to audit database or source CSVs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);a=p.parse_args()
root=a.audit.resolve();db=sqlite3.connect((root/'audit.offline.sqlite').as_uri()+'?mode=ro',uri=True)
queries={
 'all_job_task_launch_deltas':'''SELECT SUM(first_launch=arrival) equal_times,
 SUM(first_launch>arrival) positive_gaps,SUM(first_launch<arrival) negative_gaps,COUNT(*) comparable_jobs
 FROM cohort WHERE arrival IS NOT NULL AND first_launch IS NOT NULL''',
 'missing_gpu_by_role':'SELECT role,COUNT(*) n FROM task WHERE gpu IS NULL GROUP BY role ORDER BY n DESC',
 'verified_roles':'SELECT roles,COUNT(*) n FROM candidate JOIN verified USING(job_name) GROUP BY roles ORDER BY n DESC',
 'bert_by_gpu_count':"SELECT total_gpu,COUNT(*) n FROM candidate JOIN verified USING(job_name) WHERE workload='bert' GROUP BY total_gpu",
 'verified_missing_tag':'SELECT COUNT(*) n FROM candidate JOIN verified USING(job_name) WHERE required_type IS NULL',
 'verified_groups':'SELECT COUNT(DISTINCT group_id) n FROM candidate JOIN verified USING(job_name) WHERE group_id IS NOT NULL AND group_id!=""',
 'bert_single_pytorch_by_gpu_count':"SELECT total_gpu,COUNT(*) n FROM candidate JOIN verified USING(job_name) WHERE workload='bert' AND roles='PyTorchWorker' GROUP BY total_gpu",
 'bert_single_worker_by_gpu_count':"SELECT total_gpu,COUNT(*) n FROM candidate JOIN verified USING(job_name) WHERE workload='bert' AND roles='worker' GROUP BY total_gpu",
}
result={'queries':queries,'results':{}}
for key,sql in queries.items():
    cur=db.execute(sql);names=[c[0] for c in cur.description]
    result['results'][key]=[dict(zip(names,row)) for row in cur]
with (root/'instance_checks.offline.csv').open() as f:
    checks={r['job_name']:r for r in csv.DictReader(f) if r['structural_pass']=='1'}
result['results']['verified_cross_host_jobs']=sum(int(r['distinct_gpu_machines'])>=2 for r in checks.values())
result['results']['bert_cross_host_jobs']=sum(int(checks[j]['distinct_gpu_machines'])>=2 for j, in db.execute("SELECT job_name FROM candidate JOIN verified USING(job_name) WHERE workload='bert'"))
result['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(root/'followup.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result['results'],ensure_ascii=False,indent=2))
