"""Step 30: a deterministic budget sweep, measured independently per window."""
import argparse
import gc
import gzip
import json
import os
import platform
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ai_cluster_agent.release_adaptive import (CALIBRATION_SHA, PRIMARY, REFERENCES, RULES,
                                               TOLERANCE_PCT, VARIANTS, controller)
from ai_cluster_agent.release_budget import BUDGETS, CAPACITIES, Projection, inputs
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

HISTORY = Path("runs/release-cost-step29/optimization")
PREVIOUS = "0f7ea72a7a0214fbfa674e0497f40aa1d3438882895f8821063536a5f10ba9e5"
OLD = Path("runs/release-budget-step28/primary")
TRACE_SHA = "fa097bf7e9b7e047e2d22583219c98518ba0db238d15c53f1ee0e879bc69c41d"
SOURCES = [Path("scripts/benchmark-release-adaptive.py"),
           Path("src/ai_cluster_agent/release_adaptive.py")]


def measure(batch):
    cpu, tasks, out, coefficient, rounds = batch
    os.sched_setaffinity(0, {cpu})
    projection = Projection(OLD/"projection.so")
    files = {}
    for c, i, jobs in tasks:
        runs, schedule, timing = {}, [], {v:[] for v in VARIANTS}
        order = list(VARIANTS)
        rng = random.Random(300000+100*c+i)
        for v in ("plain_5", PRIMARY):
            controller(jobs, c, v, projection, coefficient).run()
        gc.collect()
        gc.disable()
        try:
            for trial in range(rounds):
                if trial % 2:
                    order.reverse()
                else:
                    rng.shuffle(order)
                schedule.append(list(order))
                for variant in order:
                    engine = controller(jobs, c, variant, projection, coefficient)
                    result = engine.run()
                    check(runs.setdefault(variant, result) == result,
                          f"non-repeatable decision {variant} {c} {i}")
                    timing[variant].append(engine.times)
        finally:
            gc.enable()
        path = out/f"gpu{c:02}-{i:03}.json.gz"
        data = dict(cpu=cpu, gpu=c, window=i, runs=runs, schedule=schedule, timing_ns=timing)
        with gzip.GzipFile(path, "xb", compresslevel=1, mtime=0) as f:
            f.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
        files[path.name] = sha(path)
        print(cpu, path.name, flush=True)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--cpus", default="2,4,8,10")
    args = parser.parse_args()
    out = args.output
    cpus = list(map(int, args.cpus.split(",")))
    check(len(set(cpus)) == len(cpus) and set(cpus) <= os.sched_getaffinity(0), "CPU affinity")
    check(args.rounds >= 3 and args.rounds % 2, "use odd number of trials")
    calibration = checked_json(args.calibration, CALIBRATION_SHA)
    old = checked_json(OLD/"traces.json", TRACE_SHA)
    prior = checked_json(OLD/"protocol.json", old["protocol"])
    step29 = checked_json(HISTORY/"verification.json", PREVIOUS)
    opt = checked_json(HISTORY/"protocol.json", step29["protocol"])
    code = {**prior["code"], **opt["code"], **{str(p):sha(p) for p in SOURCES}}
    check(all(sha(Path(p)) == h for p,h in code.items()), "changed upstream source")
    check(calibration["library"] == sha(OLD/"projection.so") == prior["library"]
          and calibration["synthetic_only"], "calibration mismatch")
    out.mkdir(parents=True)
    coefficient = calibration["tenth_ns"]
    digest = write_json(out/"protocol.json", dict(scenario="w48-x1", split="development",
                prior=PREVIOUS, fixed_traces=TRACE_SHA, history=old["protocol"], cpus=cpus,
                rounds=args.rounds, code=code, calibration=CALIBRATION_SHA, tenth_ns=coefficient,
                variants=VARIANTS, rules=RULES, budgets=BUDGETS, gpu=CAPACITIES,
                primary=PRIMARY, references=REFERENCES, tolerance_pct=TOLERANCE_PCT,
                python=platform.python_version()))
    batches = [[] for _ in cpus]
    items = list(inputs())
    for c in CAPACITIES:
        group = [item for item in items if item[0] == c]
        check(len(group) == 20, "window count")
        random.Random(30+c).shuffle(group)
        for k, item in enumerate(group):
            batches[k % len(cpus)].append(item)
    files = {}
    work = [(cpu, batch, out, coefficient, args.rounds) for cpu,batch in zip(cpus,batches)]
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        for result in pool.map(measure, work):
            files.update(result)
    check(len(files) == 60 and all(sha(Path(p)) == h for p,h in code.items()), "incomplete run")
    write_json(out/"traces.json", dict(protocol=digest, files=files))


if __name__ == "__main__":
    main()
