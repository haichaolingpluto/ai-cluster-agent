#!/usr/bin/env python3
"""Real NS-3 packets unlock dependent GPU work; each GPU domain edge is an NS-3 event."""
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.cli import ROOT,DEFAULT_CONFIG,load_config
from ai_cluster_agent.gpu_service import managed_gpu
config=load_config(DEFAULT_CONFIG)
trace='/home/a/accel-sim-framework/hw_run/ubench/11.0/l1_bw_32f/NO_ARGS/traces/kernelslist.g'
run=ROOT/'runs'/('ns3-causal-'+time.strftime('%Y%m%dT%H%M%S'))
run.mkdir(parents=True)
binary=ROOT/'runs/bin/causal-reference'
if not binary.exists(): raise SystemExit('Run scripts/build-ns3-reference.sh first')
results=[]
for label,rate in [('slow',1000),('fast',10000)]:
    directory=run/label;directory.mkdir()
    with contextlib.ExitStack() as stack:
        c0,p0=stack.enter_context(managed_gpu(config,directory/'gpu0'))
        c1,p1=stack.enter_context(managed_gpu(config,directory/'gpu1',gpu_id='gpu-1'))
        # Probe sessions can disconnect; daemon state persists until the NS-3 client connects.
        c0.request({'cmd':'bye'},'bye');c1.request({'cmd':'bye'},'bye')
        output=directory/'result.json'
        command=[str(binary),f'--port0={p0}',f'--port1={p1}',f'--trace={trace}',f'--rateMbps={rate}',f'--output={output}']
        with (directory/'ns3.log').open('w') as log:
            subprocess.run(command,cwd=directory,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=float(os.environ.get("NS3_REFERENCE_TIMEOUT", "600")))
        result=json.loads(output.read_text())
        assert result['input_start_ps']<result['a_submit_ps']<result['a_finish_ps']<result['transfer_finish_ps']
        assert result['transfer_finish_ps']==result['b_submit_ps']<result['b_finish_ps']
        assert result['c_finish_ps']>result['input_start_ps']
        assert result['edges_gpu0']>result['core_cycles_gpu0']
        assert result['edges_gpu1']>result['core_cycles_gpu1']
        results.append(result)
slow,fast=results
assert slow['b_finish_ps']>fast['b_finish_ps']
assert slow['a_finish_ps']-slow['a_submit_ps']==fast['a_finish_ps']-fast['a_submit_ps']
assert slow['transfer_finish_ps']-slow['a_finish_ps']>fast['transfer_finish_ps']-fast['a_finish_ps']
report={'passed':True,'scope':'two GPUs, one trace, paced UDP, reference clock-edge stepping','results':results,
        'unsupported':['general workload runtime','heterogeneous GPUs','AllReduce','shared GPU interference','LLM/RL']}
(run/'results.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'passed':True,'slow_job_finish_ps':slow['b_finish_ps'],'fast_job_finish_ps':fast['b_finish_ps'],'results':str(run/'results.json')},indent=2))
