#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.cli import ROOT
from ai_cluster_agent.runner import run_scenario
p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');p.add_argument('--existing-gpu-result');a=p.parse_args();evidence=[]

def load_run(file):
 s=run_scenario(ROOT/file);evidence.append(s);r=json.loads(Path(s['result']).read_text());assert r['passed'],r.get('error');return r

def verify(r):
 assert r['resources_final']['active_reservations']==0
 for g in r['resources_final']['gpus'].values():assert not g['reserved'] and g['vram_used_bytes']==0
 for j in r['jobs']:
  if 'lease' in j:assert j['lease']['status']=='released' and j['lease']['release_ps']==j['finish_ps']
 for e in r['events']:
  for n in e['resources']['nodes'].values():assert n['cpu_used']<=n['cpu_capacity'] and n['ram_used_bytes']<=n['ram_capacity_bytes']

r=load_run('configs/persistent-cpu-network.json');verify(r)
j={v['id']:v for v in r['jobs']};assert j['contender']['lease']['start_ps']>=j['resident']['finish_ps']
net_done=next(e for e in r['events'] if e['event']=='stage_done' and e['job']=='resident' and e['stage']=='communicate')
assert net_done['resources']['gpus']['gpu-0']['reserved']
cycle=load_run('configs/persistent-cpu-cycle.json');verify(cycle);assert cycle['metrics']['unfinished_jobs']==0
assert cycle['metrics']['observation_window_ps']==2000000


def verify_gpu(r):
 verify(r);assert r['metrics']['completed_jobs']==3
 ss={(s['job'],s['id']):s for s in r['stages']};j={v['id']:v for v in r['jobs']}
 assert ss['contender','compute']['start_ps']>=j['resident-v100']['finish_ps']
 assert ss['resident-v100','compute-1']['start_ps']>=ss['resident-v100','sync-in']['finish_ps']
 for e in r['events']:
  if e.get('job')=='resident-v100' and e['event']=='stage_done':assert e['resources']['gpus']['gpu-0']['reserved']
 assert r['gpu_metrics']['gpu-0']['reserved_ps']>r['gpu_metrics']['gpu-0']['active_execution_ps']
 assert r['gpu_metrics']['gpu-1']['core_cycles']>0

if a.gpu:
 s=run_scenario(ROOT/'configs/persistent-heterogeneous-demo.json');evidence.append(s);verify_gpu(json.loads(Path(s['result']).read_text()))
if a.existing_gpu_result:verify_gpu(json.loads(Path(a.existing_gpu_result).read_text()));evidence.append({'passed':True,'result':a.existing_gpu_result,'validated_existing':True})
from datetime import datetime,timezone
out=ROOT/'runs'/('persistent-suite-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
out.write_text(json.dumps({'passed':True,'runs':evidence},indent=2));print(json.dumps({'passed':True,'report':str(out)},indent=2))
