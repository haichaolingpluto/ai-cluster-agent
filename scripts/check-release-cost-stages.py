"""Independent single-worker before/after stage check on 32 GPUs, B=5."""
import argparse
import csv
import gc
import importlib.util
import json
import os
import random
from pathlib import Path
from time import perf_counter_ns as tick

from ai_cluster_agent.release_budget import inputs
from ai_cluster_agent.release_cost import MODES, Profile, STAGES, TimedProjection, load_control
from ai_cluster_agent.release_cost_fast import Fast
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json


class PackedProfile(Fast):
    """Use entry/exit marks within the optimized path, with no change to actions."""
    def orders(self):
        self.t1 = tick()
        result = super().orders()
        self.t2 = tick()
        return result

    def pack_and_score(self, since, orders):
        self.t3 = tick()
        return super().pack_and_score(since, orders)

    def decide(self):
        start = tick()
        result = super().decide()
        stop = tick()
        reason = result[2]
        if reason in ("single", "aged"):
            self.marks = (stop-start, 0, 0, 0, 0, 0, 0)
        else:
            t3 = self.t3 if reason == "scored" else stop
            t4, t5 = ((self.projection.start, self.projection.end)
                      if reason == "scored" else (stop, stop))
            self.marks = (self.t1-start, 0, self.t2-self.t1, t3-self.t2, t4-t3, t5-t4, stop-t5)
        return result

    def choose(self):
        sender = super().choose()
        self.parts.append((*self.marks, self.times[-1][0]-sum(self.marks)))
        return sender


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    bench = Path("scripts/benchmark-release-cost.py")
    opt = args.root/"optimization"
    meta = json.loads((opt/"verification.json").read_text())
    protocol = checked_json(opt/"protocol.json", meta["protocol"])
    check(all(sha(Path(f)) == h for f,h in protocol["code"].items()), "changed implementation")
    spec = importlib.util.spec_from_file_location("step29", bench)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.history()
    control = load_control().Pruned
    project = TimedProjection(baseline.PRIOR/"primary/projection.so")
    rows = []
    out = args.root/"stages"
    out.mkdir()
    rng = random.Random(2905)
    for c, i, jobs in inputs():
        if c != 32:
            continue
        path = opt/f"gpu32-b05-{i:03}.json.gz"
        check(sha(path) == meta["files"][path.name], "changed original trial")
        prior = {m: control(jobs, c, m+"_5", project).run() for m in MODES}
        order = [(m, version) for m in MODES for version in ("profile", "packed")]
        gc.collect()
        gc.disable()
        try:
            for trial in range(9):
                if trial % 2 == 0:
                    rng.shuffle(order)
                else:
                    order.reverse()
                for mode, version in order:
                    if version == "profile":
                        engine = Profile(jobs, c, mode+"_5", project, control, mode)
                    else:
                        engine = PackedProfile(jobs, c, mode+"_5", project, version)
                        engine.parts = []
                    result = engine.run()
                    check(result == prior[mode], "stage probe changed outcome")
                    parts = ([s[7:] for s in engine.samples] if version == "profile" else engine.parts)
                    check(all(min(t) >= 0 and sum(t) == pair[0] for t,pair in
                              zip(parts, engine.times, strict=True)), "nonadditive stage timing")
                    rows.append(dict(gpu=c, budget=5, window=i, trial=trial, policy=mode,
                                     driver=mode, method=version, decisions=len(parts),
                                     wall_ns=sum(t[0] for t in engine.times),
                                     thread_ns=sum(t[1] for t in engine.times),
                                     **{k:sum(x) for k,x in zip(STAGES, zip(*parts), strict=True)}))
        finally:
            gc.enable()
        print(i, flush=True)
    with (out/"trials.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"verification.json", dict(script=sha(Path(__file__)), cpu=args.cpu,
               source=sha(opt/"verification.json"), trials=sha(out/"trials.csv"), rounds=9,
               matched_runs=len(rows), matched_decisions=sum(r["decisions"] for r in rows)))


if __name__ == "__main__":
    main()
