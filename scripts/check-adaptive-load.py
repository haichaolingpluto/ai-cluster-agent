"""Secondary control. Replace only observed block counts by six per unfinished job."""
import argparse
import csv
import gc
import gzip
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from ai_cluster_agent.release_adaptive import Adaptive, CALIBRATION_SHA, PRIMARY, controller
from ai_cluster_agent.release_budget import Projection, candidates, inputs
from ai_cluster_agent.release_cost_fast import Fast
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

OLD = Path("runs/release-budget-step28/primary")
LABELS = ("rscs_3", "rscs_5", PRIMARY, "rscs_mean_blocks")
ROUNDS = 5


class MeanBlocks(Adaptive):
    def orders(self):
        n = computes = 0
        for s in self.states.values():
            if s["phase"] != "done":
                n += 1
                computes += s["phase"] in ("compute", "queued")
        # Six is the central block count of the independent 2/6/10 fixtures.
        cost = (self.tenth_ns*n*(7*n+computes)+9)//10
        target, floor, ceiling = self.rule
        cap = min(ceiling, max(floor, target*1000//cost))
        self.observation = (n, 6*n, computes, cost, cap)
        if cap != self.cap:
            self.last_key = None
            self.cap = cap
        return Fast.orders(self)


def reference(jobs, c, native, coefficient):
    engine = MeanBlocks(jobs, c, PRIMARY, native, coefficient)
    engine.capture = True
    run = engine.run()
    audit = run.pop("audit")
    for row, obs in zip(audit, run["budgets"], strict=True):
        if obs is None:
            check(row["reason"] in ("single","aged"), "forced choice")
            continue
        snap = row["snapshot"]
        n = len(snap["jobs"])
        u = sum(s["phase"] in ("compute","queued") for s in snap["jobs"].values())
        estimate = (coefficient*n*(7*n+u)+9)//10
        cap = 5 if estimate*5 <= 100000 else 4 if estimate*4 <= 100000 else 3
        check(obs == (n,6*n,u,estimate,cap) and
              row["orders"] == candidates(snap, "rscs", cap), "wrong budget or pool")
        if row["costs"]:
            check(row["costs"] == native(snap, row["since"], row["orders"]), "score difference")
    return run


def measure(batch):
    cpu, work, root, coefficient, hashes = batch
    os.sched_setaffinity(0, {cpu})
    native = Projection(OLD/"projection.so")
    rows = []
    for c, i, jobs in work:
        path = root/"primary"/f"gpu{c:02}-{i:03}.json.gz"
        check(sha(path) == hashes[path.name], "changed reference")
        with gzip.open(path) as f:
            prev = json.load(f)["runs"]
        ref = reference(jobs, c, native, coefficient)
        samples, outputs = {v:[] for v in LABELS}, {}
        rng = random.Random(310000+c*100+i)
        order = list(LABELS)
        gc.collect()
        gc.disable()
        try:
            for k in range(ROUNDS):
                if k % 2:
                    order.reverse()
                else:
                    rng.shuffle(order)
                for v in order:
                    e = (MeanBlocks(jobs,c,PRIMARY,native,coefficient) if v=="rscs_mean_blocks"
                         else controller(jobs,c,v,native,coefficient))
                    result = e.run()
                    check(outputs.setdefault(v,result) == result, "nondeterministic replay")
                    samples[v].append(sum(w for w,_ in e.times)/1e6)
        finally:
            gc.enable()
        for v in LABELS:
            result = outputs[v]
            if v == "rscs_mean_blocks":
                check(result == ref, "control mismatch")
            else:
                check(json.loads(json.dumps(result)) == prev[v], "changed primary trace")
            rows.append(dict(gpu=c,window=i,variant=v,mean_jct_us=result["metrics"]["mean_jct_us"],
                             scores=result["metrics"]["candidate_evaluations"],
                             wall_ms=median(samples[v]), **{f"trial_{k}":t for k,t in enumerate(samples[v])}))
        print(c, i, cpu, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cpus", default="2,4,8,10")
    args = parser.parse_args()
    root = args.root
    cpus = list(map(int,args.cpus.split(",")))
    check(len(set(cpus)) == len(cpus) and set(cpus) <= os.sched_getaffinity(0), "CPU affinity")
    evidence = json.loads((root/"verified/verification.json").read_text())
    meta = checked_json(root/"primary/traces.json",evidence["traces"])
    protocol = checked_json(root/"primary/protocol.json",meta["protocol"])
    cal = checked_json(root/"calibration.json", CALIBRATION_SHA)
    check(all(sha(Path(p)) == h for p,h in protocol["code"].items()) and
          sha(OLD/"projection.so")==cal["library"], "changed sources")
    batches = {cpu:[] for cpu in cpus}
    with (root/"verified/windows.csv").open() as f:
        assignments = {(int(r["gpu"]),int(r["window"])):int(r["cpu"]) for r in csv.DictReader(f)}
    for c,i,jobs in inputs():
        batches[assignments[c,i]].append((c,i,jobs))
    out = root/"load-control"
    out.mkdir()
    tasks = [(cpu,work,root,cal["tenth_ns"],meta["files"]) for cpu,work in batches.items()]
    with ProcessPoolExecutor(len(tasks)) as pool:
        rows = [r for block in pool.map(measure,tasks) for r in block]
    with (out/"windows.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"verification.json",dict(script=sha(Path(__file__)), windows=sha(out/"windows.csv"),
               traces=evidence["traces"], rounds=ROUNDS, runs=len(rows)*ROUNDS, cpus=cpus))


if __name__=="__main__":
    main()
