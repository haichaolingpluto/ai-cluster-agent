#!/usr/bin/env python3
"""Fast real-NS3 tests plus optional real-GPU DAG/gang validation."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.cli import ROOT,DEFAULT_CONFIG
from ai_cluster_agent.runner import run_scenario

parser=argparse.ArgumentParser();parser.add_argument('--gpu',action='store_true',help='also run five kernels in the detailed reference GPU model');parser.add_argument('--existing-gpu-result',help='validate an already completed demo without rerunning it');args=parser.parse_args()
results=[]
base=json.loads((ROOT/'configs/runtime-cpu-network.json').read_text());base['cluster_config']=str(DEFAULT_CONFIG)

def run(value):
    with tempfile.TemporaryDirectory() as tmp:
        scenario=Path(tmp)/'scenario.json';scenario.write_text(json.dumps(value))
        summary=run_scenario(scenario)
    result=json.loads(Path(summary['result']).read_text());results.append(summary)
    observed=[json.loads(line) for line in (Path(summary['run_directory'])/'events.jsonl').read_text().splitlines()]
    assert observed==result['events'], 'stream and final event history diverged'
    return result

def successful(result):
    assert result['passed'],result.get('error')
    assert result['metrics']['unfinished_jobs']==0
    assert result['resources_final']['active_reservations']==0
    for n in result['resources_final']['nodes'].values():assert n['cpu_used']==0 and n['ram_used_bytes']==0
    for g in result['resources_final']['gpus'].values():assert not g['reserved'] and g['vram_used_bytes']==0
    for event in result['events']:
        for n in event['resources']['nodes'].values():assert n['cpu_used']<=n['cpu_capacity'] and n['ram_used_bytes']<=n['ram_capacity_bytes']
    for stage in result['stages']:
        assert stage['status']=='done' and stage['ready_ps']<=stage['start_ps']<=stage['finish_ps']
        if stage['kind']=='network':assert stage['received_bytes']==stage['sent_bytes']==65536

def stages(result):return {(s['job'],s['id']):s for s in result['stages']}

slow=run(base);successful(slow);s=stages(slow)
assert s['fork-join','right']['start_ps']==s['fork-join','left']['finish_ps']
assert s['fork-join','right']['queue_wait_ps']==1000000
assert s['fork-join','join']['start_ps']>=max(s['fork-join','left']['finish_ps'],s['fork-join','right']['finish_ps'])
assert any(e['event']=='resource_wait' and e['detail']=='ram:worker-0' for e in slow['events'])
fast_input=copy.deepcopy(base)
for link in fast_input['network']['links']:link['rate_bps']*=10
fast=run(fast_input);successful(fast)
assert fast['metrics']['mean_jct_ps']<slow['metrics']['mean_jct_ps']

capacity=copy.deepcopy(base);capacity['jobs']=[{'id':'a','arrival_ps':0,'stages':[{'id':'cpu','kind':'cpu','node':'worker-0','duration_ps':1000000,'cpu_cores':2,'ram_bytes':0}]},{'id':'b','arrival_ps':0,'stages':[{'id':'cpu','kind':'cpu','node':'worker-0','duration_ps':1000000,'cpu_cores':1,'ram_bytes':0}]}]
small=run(capacity);successful(small)
capacity['node_overrides']['worker-0']['cpu_cores']=3
large=run(capacity);successful(large)
assert stages(small)['b','cpu']['queue_wait_ps']==1000000
assert stages(large)['b','cpu']['queue_wait_ps']==0
assert large['metrics']['mean_jct_ps']<small['metrics']['mean_jct_ps']

failure=copy.deepcopy(capacity);failure['time_limit_ps']=500000
unfinished=run(failure)
assert not unfinished['passed'] and unfinished['metrics']['completed_jobs']==0 and unfinished['metrics']['unfinished_jobs']==2
assert all(j['status']=='unfinished' for j in unfinished['jobs'])
assert 'time limit' in unfinished['error']


def verify_gpu(result):
    assert result['passed'] and result['metrics']['completed_jobs']==3
    assert result['resources_final']['active_reservations']==0
    ss=stages(result)
    assert ss['pipeline','compute-a']['start_ps']>=ss['pipeline','input']['finish_ps']
    assert ss['pipeline','transfer']['start_ps']>=ss['pipeline','compute-a']['finish_ps']
    assert ss['pipeline','compute-b']['start_ps']>=ss['pipeline','transfer']['finish_ps']
    assert ss['pipeline','compute-a']['queue_wait_ps']>0
    assert ss['gang','ranks']['queue_wait_ps']>0
    gang=ss['gang','ranks'];rank_events=[e for e in result['events'] if e['event']=='rank_done' and e['job']=='gang']
    assert len(rank_events)==2 and gang['finish_ps']==max(e['time_ps'] for e in rank_events)
    assert all(e['resources']['gpus']['gpu-0']['reserved'] and e['resources']['gpus']['gpu-1']['reserved'] for e in rank_events)
    assert ss['pipeline','transfer']['received_bytes']==65536
    for g in result['gpu_metrics'].values():assert g['internal_edges']>g['core_cycles']>0 and g['reserved_ps']>=g['active_execution_ps']
    for event in result['events']:
        if event['event']=='resource_wait' and event['job']=='gang':
            assert not event['resources']['gpus']['gpu-1']['reserved'], 'failed gang allocated its otherwise free GPU'
    for n in result['resources_final']['nodes'].values():assert n['cpu_used']==0 and n['ram_used_bytes']==0
    for g in result['resources_final']['gpus'].values():assert not g['reserved'] and g['vram_used_bytes']==0

if args.gpu:
    summary=run_scenario(ROOT/'configs/runtime-demo.json');results.append(summary);verify_gpu(json.loads(Path(summary['result']).read_text()))
if args.existing_gpu_result:
    verify_gpu(json.loads(Path(args.existing_gpu_result).read_text()));results.append({'passed':True,'result':args.existing_gpu_result,'validated_existing':True})
report={'passed':True,'runs':results,'scope':'DAG, resource contention, TCP, capacity changes and incomplete-run accounting'}
from datetime import datetime,timezone
output=ROOT/'runs'/('runtime-suite-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
output.write_text(json.dumps(report,indent=2))
print(json.dumps({'passed':True,'runs':len(results),'report':str(output)},indent=2))
