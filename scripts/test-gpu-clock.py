#!/usr/bin/env python3
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.cli import ROOT, DEFAULT_CONFIG, load_config
from ai_cluster_agent.gpu_service import managed_gpu

config=load_config(DEFAULT_CONFIG)
trace=Path('/home/a/accel-sim-framework/hw_run/ubench/11.0/l1_bw_32f/NO_ARGS/traces/kernelslist.g')
two=Path('/home/a/accel-sim-framework/scratch_runs/cosim_repro/two-kernel-task/kernelslist.g')
run=ROOT/'runs'/('gpu-clock-'+time.strftime('%Y%m%dT%H%M%S'))
results=[]

def submit(c,id,t,tr=trace):
    return c.request({'cmd':'submit','task_id':id,'trace':str(tr),'submit_ps':t},'submitted')[-1]

def finish(c,t,quantum):
    done=[]; cycles=0; edges=0; steps=0
    while not done:
        events=c.request({'cmd':'advance_ps','until_ps':t+quantum},'advanced')
        ack=events[-1]; assert ack['now_ps']>=t
        assert ack['now_ps']<=t+quantum
        t=ack['now_ps']; steps+=1; cycles+=ack['advanced_cycles'];edges+=ack['internal_edges']
        done=[e for e in events if e['event']=='done']
        if steps>10000: raise AssertionError('progress timeout')
    assert all(e['finish_ps']==t for e in done)
    return done,ack,cycles,edges

for mode in ['none','epoch']:
    for quantum in [100_000_000,1_000_000]:
        with managed_gpu(config,run/f'{mode}-{quantum}',reset_mode=mode) as (c,_):
            durations=[]
            for index,tr in enumerate([trace,two,trace]):
                start=100_000_000_000+index*1_000_000_000
                submit(c,f'job-{index}',start,tr)
                done,ack,cycles,edges=finish(c,start,quantum)
                e=done[0];durations.append(e['finish_ps']-start)
                assert e['completed_kernels']==e['total_kernels']==(2 if tr==two else 1)
                assert e['cycles']==cycles
                assert edges>cycles, 'non-core domains must be counted separately'
                assert not ack['pending']
                results.append({'case':f'{mode}-{quantum}-{index}','elapsed_ps':durations[-1],'cycles':cycles,'internal_edges':edges,'completed_kernels':e['completed_kernels']})
            assert durations[1]>durations[0]
            # init() resets clocks/counters, but is not a fresh-process cold reset.
            # Repeated-task behavior is checked across identical histories below.

# Interleaved task submission at a granted horizon, monotonic exact timestamps.
with managed_gpu(config,run/'interleaved') as (c,_):
    start=100_000_000_000; submit(c,'a',start)
    early=c.request({'cmd':'advance_ps','until_ps':start+1_000_000},'advanced')[-1]
    assert early['pending'] and early['now_ps']==start+1_000_000
    submit(c,'b',early['now_ps'])
    done=[]; t=early['now_ps']
    while len(done)<2:
        events=c.request({'cmd':'advance_ps','until_ps':t+100_000_000},'advanced');t=events[-1]['now_ps']
        done.extend(e for e in events if e['event']=='done')
    assert {e['task_id'] for e in done}=={'a','b'}
    assert all(e['finish_ps']>=e['submit_ps'] for e in done)
    results.append({'case':'interleaved','done':done})

with managed_gpu(config,run/'protocol') as (c,_):
    submit(c,'a',0)
    next_ps=c.request({'cmd':'peek'},'peeked')[-1]['next_ps']
    for request in [{'cmd':'step','at_ps':next_ps+1},{'cmd':'advance_ps','until_ps':'-1'},{'cmd':'submit','task_id':'a','trace':str(trace),'submit_ps':0}]:
        try: c.request(request,'stepped' if request['cmd']=='step' else 'submitted')
        except RuntimeError: pass
        else: raise AssertionError('invalid request accepted')
    before=c.request({'cmd':'peek'},'peeked')[-1]['next_ps']; assert before==next_ps
    step=c.request({'cmd':'step','at_ps':next_ps},'stepped')[-1]
    assert step['now_ps']==next_ps and step['internal_edges']==1
    assert step['advanced_cycles']==1
    results.append({'case':'strict-step-errors','passed':True})

# Hitting a hardware simulation cap is an error, never a successful done event.
with managed_gpu(config,run/'limit',limit_cycles=100) as (c,_):
    submit(c,'limit',0)
    try: finish(c,0,100_000_000)
    except RuntimeError as error:
        assert 'limit reached' in str(error)
        results.append({'case':'simulation-cap-fails-closed','passed':True})
    else: raise AssertionError('simulation cap reported success')

# Additional unequal, non-integer-MHz clock domains; absolute edge timestamps
# must remain invariant under different observation horizons.
frequency_durations=[]
for quantum in [100_000_000, 1_000_000]:
    with managed_gpu(config,run/f"fractional-{quantum}",clock_domains="1097.25:1031.5:777.25:853.75") as (c,_):
        start=50_000_000_000;submit(c,'fractional',start)
        done,ack,cycles,edges=finish(c,start,quantum)
        frequency_durations.append(done[0]['finish_ps']-start)
        results.append({'case':f'fractional-{quantum}','elapsed_ps':frequency_durations[-1],'cycles':cycles,'internal_edges':edges})
assert len(set(frequency_durations))==1

# The clock result must not depend on the requested observation quantum.
for mode in ['none','epoch']:
    for index in range(3):
        durations=[x['elapsed_ps'] for x in results if x['case'] in [f'{mode}-100000000-{index}',f'{mode}-1000000-{index}']]
        assert len(set(durations))==1, durations
(run/'results.json').write_text(json.dumps({'passed':True,'results':results},indent=2))
print(json.dumps({'passed':True,'cases':len(results),'results':str(run/'results.json')},indent=2))
