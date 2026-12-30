"""Step 31: independent paired runs on the unchanged step-30 workload."""
import argparse
import gc
import gzip
import json
import os
import platform
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ai_cluster_agent.release_adaptive import CALIBRATION_SHA
from ai_cluster_agent.release_benefit import CONTROLS, DESIGN, PRIMARY, VARIANTS, controller
from ai_cluster_agent.release_budget import CAPACITIES, Projection, inputs
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

OLD = Path("runs/release-adaptive-step30")
LIB = Path("runs/release-budget-step28/primary/projection.so")
TRACE_SHA = "79081d3178c5b16b109e71f14523064561523d44fb2fff451b4435976a69fbab"
ROUNDS = 9


def measure(batch):
    cpu, items, out, coefficient, history = batch
    os.sched_setaffinity(0, {cpu})
    projection = Projection(LIB)
    files = {}
    for c, i, jobs in items:
        runs, schedule, timing = {}, [], {v:[] for v in VARIANTS}
        rng = random.Random(310000+100*c+i)
        order = list(VARIANTS)
        for v in (PRIMARY,"plain_5","rscs_adaptive"):
            controller(jobs,c,v,projection,coefficient).run()
        gc.collect()
        gc.disable()
        try:
            for trial in range(ROUNDS):
                if trial % 2:
                    order.reverse()
                else:
                    rng.shuffle(order)
                schedule.append(list(order))
                for v in order:
                    engine = controller(jobs,c,v,projection,coefficient)
                    run = engine.run()
                    check(runs.setdefault(v,run) == run, f"repeat changed {c} {i} {v}")
                    timing[v].append(engine.times)
        finally:
            gc.enable()
        # Read previous outputs only after completing all new decisions.
        name = f"gpu{c:02}-{i:03}.json.gz"
        path = OLD/"primary"/name
        check(sha(path) == history[name], "previous trace changed")
        with gzip.open(path) as f:
            previous = json.load(f)["runs"]
        for v in CONTROLS:
            check(json.loads(json.dumps(runs[v])) == previous[v], "control mismatch")
        data = dict(cpu=cpu,gpu=c,window=i,runs=runs,schedule=schedule,timing_ns=timing)
        with gzip.GzipFile(out/name,"xb",compresslevel=1,mtime=0) as f:
            f.write(json.dumps(data,separators=(",",":"),allow_nan=False).encode())
        files[name] = sha(out/name)
        print(cpu,name,flush=True)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cpus",default="2,4,8,10")
    args = parser.parse_args()
    cpus = list(map(int,args.cpus.split(",")))
    check(len(set(cpus))==len(cpus) and set(cpus)<=os.sched_getaffinity(0),"CPU affinity")
    old = checked_json(OLD/"primary/traces.json",TRACE_SHA)
    protocol = checked_json(OLD/"primary/protocol.json",old["protocol"])
    cal = checked_json(OLD/"calibration.json",CALIBRATION_SHA)
    check(cal["library"]==sha(LIB) and protocol["tenth_ns"]==cal["tenth_ns"],"calibration changed")
    files = [Path("scripts/benchmark-release-benefit.py"),Path("src/ai_cluster_agent/release_benefit.py")]
    code = dict(protocol["code"], **{str(f):sha(f) for f in files})
    check(all(sha(Path(p))==h for p,h in code.items()),"changed upstream implementation")
    out = args.output
    out.mkdir(parents=True)
    digest = write_json(out/"protocol.json",dict(split="development",scenario="w48-x1",gpu=CAPACITIES,
            previous=TRACE_SHA,calibration=CALIBRATION_SHA,tenth_ns=cal["tenth_ns"],
            library=cal["library"], primary=PRIMARY, variants=VARIANTS,controls=CONTROLS,design=DESIGN,
            criterion="strictly lower wall and mean JCT",rounds=ROUNDS,cpus=cpus,
            python=platform.python_version(),code=code))
    batches = [[] for _ in cpus]
    items = list(inputs())
    for c in CAPACITIES:
        group = [x for x in items if x[0]==c]
        check(len(group)==20,"incomplete grid")
        random.Random(30+c).shuffle(group)
        for k, item in enumerate(group):
            batches[k%len(cpus)].append(item)
    work = [(cpu,items,out,cal["tenth_ns"],old["files"]) for cpu,items in zip(cpus,batches)]
    traces = {}
    with ProcessPoolExecutor(len(cpus)) as pool:
        for block in pool.map(measure,work):
            traces.update(block)
    check(len(traces)==60 and all(sha(Path(p))==h for p,h in code.items()),"run changed")
    write_json(out/"traces.json",dict(protocol=digest,files=traces,control_matches=60*len(CONTROLS)))


if __name__=="__main__":
    main()
