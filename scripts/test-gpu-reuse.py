#!/usr/bin/env python3
"""Regression for false deadlock after statistics epochs reset on repeated tasks."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.cli import ROOT,DEFAULT_CONFIG,load_config
from ai_cluster_agent.gpu_service import managed_gpu
trace='/home/a/accel-sim-framework/hw_run/ubench/11.0/l1_bw_32f/NO_ARGS/traces/kernelslist.g'
run=ROOT/'runs'/('gpu-reuse-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
results=[]
with managed_gpu(load_config(DEFAULT_CONFIG),run/'gpu-0') as (client,_):
    for i in range(5):
        now=100000000000+i*1000000000
        client.request({'cmd':'submit','task_id':f'reuse-{i}','trace':trace,'submit_ps':now},'submitted')
        responses=client.request({'cmd':'advance_ps','until_ps':now+200000000},'advanced')
        completed=[e for e in responses if e['event']=='done']
        assert len(completed)==1 and completed[0]['task_id']==f'reuse-{i}'
        assert not responses[-1]['pending'] and responses[-1]['now_ps']==completed[0]['finish_ps']
        assert completed[0]['cycles']>50000  # Exercises the retained deadlock detector checkpoint.
        results.append(completed[0])
report={'passed':True,'tasks':len(results),'results':results,'scope':'persistent instance; deadlock detection remains enabled'}
(run/'results.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'passed':True,'tasks':len(results),'report':str(run/'results.json')},indent=2))
