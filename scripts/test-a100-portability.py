#!/usr/bin/env python3
"""Volta SASS on A100 model: execution smoke test, not native A100 validation."""
from datetime import datetime,timezone
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.cli import ROOT,DEFAULT_CONFIG,load_config
from ai_cluster_agent.gpu_service import managed_gpu
run=ROOT/'runs'/('a100-portability-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
trace='/home/a/accel-sim-framework/hw_run/ubench/11.0/l1_bw_32f/NO_ARGS/traces/kernelslist.g'
results=[]
with managed_gpu(load_config(DEFAULT_CONFIG),run/'gpu-a100',profile='a100') as (c,_):
    assert c.hello['core_freq_hz']==1410000000,c.hello
    start=1000000000
    c.request({'cmd':'submit','task_id':'portability','trace':trace,'submit_ps':start},'submitted')
    now=start
    for _ in range(100):
        events=c.request({'cmd':'advance_ps','until_ps':now+100000000},'advanced');now=events[-1]['now_ps']
        done=[e for e in events if e['event']=='done']
        if done:
            assert done[0]['finish_ps']==now and not events[-1]['pending']
            results=done;break
    assert results,'not completed in diagnostic horizon'
(run/'result.json').write_text(json.dumps({'passed':True,'scope':'Volta binary-version-70 replay on A100 performance model','native_a100_trace':False,'hardware_accuracy_validated':False,'done':results},indent=2))
print(json.dumps({'passed':True,'result':str(run/'result.json')},indent=2))
