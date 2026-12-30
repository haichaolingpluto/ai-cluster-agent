"""Symmetric first-action pruning control for ordinary search and RSCS."""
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

from ai_cluster_agent.release_budget import (BUDGETS, REPEATS, BudgetEngine, Projection,
    action, candidates, inputs)
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

POLICIES = [f"{m}_{b}" for m in ("plain", "rscs") for b in BUDGETS]


class Pruned(BudgetEngine):
    """Apply the same exit to each pool, without changing its construction."""
    def decide(self):
        since = {i: self.states[i]["ready"] for i in self.ready()}
        overdue = [i for i in since if self.now - since[i] >= self.max_wait]
        if overdue:
            return min(overdue, key=lambda i: (since[i], i)), since, "aged", (), ()
        if len(since) == 1:
            return next(iter(since)), since, "single", (), ()
        base = self.base(since)
        snap = self.snapshot()
        orders = candidates(snap, self.mode, self.cap)
        if len(orders) == 1:
            return base, since, "empty", orders, ()
        if all(action(o, since, base) == base for o in orders[1:]):
            return base, since, "same", orders, ()
        costs = self.projection(snap, since, orders)
        best = orders[costs.index(min(costs))]
        return action(best, since, base), since, "scored", orders, costs


def verify(run, reference):
    check(all(run[k] == reference[k] for k in ("jobs", "events")), "changed outcomes")
    for new, old in zip(run["decisions"], reference["decisions"], strict=True):
        sender, count, reason, orders, costs = new
        check([sender, count, list(map(list, orders))] == [old[0], old[1], old[3]], "changed pool")
        if reason == "same":
            check(not costs and old[2] == "scored", "wrong skip")
        else:
            check(reason == old[2] and list(costs) == old[4], "wrong scores")


def measure(args):
    cpu, batch, folder, manifest = args
    os.sched_setaffinity(0, {cpu})
    projection = Projection(folder/"projection.so")
    rows = []
    for c, i, jobs in batch:
        path = folder/f"gpu{c:02}-{i:03}.json.gz"
        check(sha(path) == manifest[path.name], "changed trace")
        with gzip.open(path) as f:
            refs = json.load(f)["runs"]
        controls = [(v, flag) for v in POLICIES for flag in (False, True)]
        trials = {key: [] for key in controls}
        rng = random.Random(280000 + 100*c + i)
        Pruned(jobs, c, "plain_13", projection).run()
        gc.collect()
        gc.disable()
        try:
            for _ in range(REPEATS):
                rng.shuffle(controls)
                for v, flag in controls:
                    engine = (Pruned if flag else BudgetEngine)(jobs, c, v, projection)
                    trace = engine.run()
                    verify(trace, refs[v])
                    trials[v, flag].append((sum(t[0] for t in engine.times)/1e6,
                                             sum(t[1] for t in engine.times)/1e6,
                                             engine.candidate_evaluations,
                                             sum(d[2] == "same" for d in engine.decisions)))
        finally:
            gc.enable()
        for (v, flag), records in trials.items():
            wall, thread, evaluations, skips = zip(*records)
            check(len(set(evaluations)) == len(set(skips)) == 1, "changed work")
            rows.append(dict(gpu=c, window=i, cpu=cpu, variant=v, pruned=int(flag),
                             mean_jct_us=refs[v]["metrics"]["mean_jct_us"],
                             evaluations=evaluations[0], skipped_same=skips[0],
                             wall_ms=median(wall), cpu_ms=median(thread),
                             **{f"wall_ms_{k+1}": x for k, x in enumerate(wall)},
                             **{f"cpu_ms_{k+1}": x for k, x in enumerate(thread)}))
        print(c, i, cpu, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpus", default="4,10")
    args = parser.parse_args()
    root, out = args.input, args.output
    cpus = list(map(int, args.cpus.split(",")))
    check(len(cpus) == len(set(cpus)) and set(cpus) <= os.sched_getaffinity(0), "CPU pinning")
    verified = json.loads((root/"verified/verification.json").read_text())
    folder = root/"primary"
    metadata = checked_json(folder/"traces.json", verified["traces_sha256"])
    protocol = checked_json(folder/"protocol.json", metadata["protocol"])
    for path, digest in protocol["code"].items():
        check(sha(Path(path)) == digest, "code changed")
    check(sha(folder/"projection.so") == protocol["library"], "library changed")
    items = list(inputs())
    random.Random(28).shuffle(items)
    out.mkdir(parents=True)
    batches = [(cpu, items[k::len(cpus)], folder, metadata["files"]) for k, cpu in enumerate(cpus)]
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        rows = [row for batch in pool.map(measure, batches) for row in batch]
    with (out/"windows.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"verification.json", dict(code=sha(Path(__file__)), cpus=cpus, repeats=REPEATS,
               outcomes_checked=len(rows)*REPEATS, trace=verified["traces_sha256"],
               windows_sha256=sha(out/"windows.csv")))


if __name__ == "__main__":
    main()
