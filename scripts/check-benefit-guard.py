"""Exploratory paired run after the primary analysis. All controls are re-timed."""
import argparse
import csv
import gc
import gzip
import json
import os
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from statistics import median

from ai_cluster_agent.release_benefit import PRIMARY, controller
from ai_cluster_agent.release_budget import P, Projection, candidates, inputs
from ai_cluster_agent.release_guard import GUARD, Guard
from ai_cluster_agent.release_opportunities import audit_trace, check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

verify = import_module("verify-release-benefit")
VARIANTS = (GUARD, PRIMARY, "rscs_carry", "rscs_adaptive", "rscs_3", "rscs_5",
            "plain_3", "plain_5", "plain_13", "plain_adaptive")
ROUNDS = 9


class CheckGuard(verify.CheckDecision):
    def __call__(self, row, sender, ready):
        # Replay the original rule everywhere, including its no-gain test.
        original = dict(row,policy=PRIMARY)
        snap = row["snapshot"]
        jobs = snap["jobs"]
        base = min(ready,key=lambda j:(jobs[j]["remaining_bytes"],j))
        if row["reason"] not in ("no_gain","guard"):
            return super().__call__(original,sender,ready)
        cap = row["record"][4]
        original.update(record=row["record"][:-1]+(0,), reason="no_gain",orders=(),costs=())
        counts = super().__call__(original,base,ready)
        orders = candidates(snap,"rscs",cap)[:3]
        actions = [next((i for i in o if i in ready),base) for o in orders]
        if len(set(actions)) == 1:
            check(sender==base and row["reason"]=="no_gain" and not row["record"][-1]
                  and not row["costs"] and not row["orders"],"redundant guard")
        else:
            scores = self.native(snap,ready,orders)
            check(row["reason"]=="guard" and row["orders"]==orders and row["costs"]==scores
                  and row["record"][-1]==len(orders) and sender==actions[scores.index(min(scores))],
                  "incorrect guard")
            self.previous = ((frozenset(ready),snap["owners"],tuple(jobs),base),sender)
            counts.update(guarded=1,guard_switch=int(sender!=base),scores=len(scores))
        return counts


def measure(batch):
    cpu, group, folder, out, coefficient, files = batch
    os.sched_setaffinity(0,{cpu})
    native = Projection(verify.LIB)
    rows, digests, totals = [],{},Counter()
    for c,i,jobs in group:
        def build(v):
            if v==GUARD:
                return Guard(jobs,c,native,coefficient)
            return controller(jobs,c,v,native,coefficient)

        for v in (GUARD,"plain_5","rscs_adaptive"):
            build(v).run()
        results, timing, schedule = {},{v:[] for v in VARIANTS},[]
        rng = random.Random(319000+100*c+i)
        order = list(VARIANTS)
        gc.collect()
        gc.disable()
        try:
            for trial in range(ROUNDS):
                if trial%2:
                    order.reverse()
                else:
                    rng.shuffle(order)
                schedule.append(list(order))
                for v in order:
                    engine = build(v)
                    run = engine.run()
                    check(results.setdefault(v,run)==run,"repeat changed")
                    timing[v].append(engine.times)
        finally:
            gc.enable()
        name = f"gpu{c:02}-{i:03}.json.gz"
        check(sha(folder/name)==files[name],"primary changed")
        with gzip.open(folder/name) as f:
            old = json.load(f)
        check(old["cpu"]==cpu,"CPU changed")
        engine = build(GUARD)
        engine.capture = True
        replay = engine.run()
        audit = replay.pop("audit")
        check(results[GUARD]==replay,"guard replay mismatch")
        for k,(row,b) in enumerate(zip(audit,replay["budgets"],strict=True)):
            row.update(ordinal=k,record=b)
        counts = audit_trace(jobs,dict(replay,audit=audit),CheckGuard(native,coefficient))
        check(counts["scores"]==replay["metrics"]["candidate_evaluations"],"count mismatch")
        totals.update({k:counts[k] for k in ("guarded","guard_switch","decisions","scores","no_gain")})
        for v,r in results.items():
            if v!=GUARD:
                check(json.loads(json.dumps(r))==old["runs"][v],"control changed")
                totals["matched"] += 1
            check(all(len(t)==len(r["decisions"]) and all(x>0 and y>0 for x,y in t)
                      for t in timing[v]),"bad timing")
            wall, cpu_ms = [median(sum(x[k] for x in t)/1e6 for t in timing[v]) for k in (0,1)]
            rows.append(dict(gpu=c,window=i,variant=v,wall_ms=wall,cpu_ms=cpu_ms,
                        scores=r["metrics"]["candidate_evaluations"],mean_jct_us=r["metrics"]["mean_jct_us"],
                        mean_wait_us=r["metrics"]["mean_waiting_us"],
                        guarded=counts["guarded"] if v==GUARD else 0,
                        guard_switch=counts["guard_switch"] if v==GUARD else 0))
        data = dict(gpu=c,window=i,cpu=cpu,schedule=schedule,run=replay,timing_ns=timing)
        with gzip.GzipFile(out/name,"xb",compresslevel=1,mtime=0) as f:
            f.write(json.dumps(data,separators=(",",":"),allow_nan=False).encode())
        digests[name] = sha(out/name)
        print(cpu,name,flush=True)
    return rows,digests,totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    folder,out = args.input,args.output
    digest = sha(folder/"traces.json")
    meta = checked_json(folder/"traces.json",digest)
    p = checked_json(folder/"protocol.json",meta["protocol"])
    files = (Path(__file__),Path(verify.__file__),Path("src/ai_cluster_agent/release_guard.py"))
    code = dict(p["code"],**{str(f):sha(f) for f in files})
    check(all(sha(Path(f))==h for f,h in code.items()) and sha(verify.LIB)==p["library"],"code changed")
    groups = {cpu:[] for cpu in p["cpus"]}
    for c,i,jobs in inputs():
        with gzip.open(folder/f"gpu{c:02}-{i:03}.json.gz") as f:
            cpu = json.load(f)["cpu"]
        groups[cpu].append((c,i,jobs))
    out.mkdir(parents=True)
    protocol = write_json(out/"protocol.json",dict(primary=digest,code=code,variants=VARIANTS,
                          rounds=ROUNDS,exploratory=True,rule="zero gain permits first three only"))
    rows, hashes, totals = [],{},Counter()
    with ProcessPoolExecutor(len(groups)) as pool:
        work = [(cpu,group,folder,out,p["tenth_ns"],meta["files"]) for cpu,group in groups.items()]
        for block,raw,counts in pool.map(measure,work):
            rows.extend(block)
            hashes.update(raw)
            totals.update(counts)
    check(len(hashes)==60 and totals["matched"]==540 and all(sha(Path(f))==h for f,h in code.items()),
          "incomplete comparison or changed code")
    with (out/"windows.csv").open("x") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"verification.json",dict(protocol=protocol,files=hashes,totals=totals,
               windows=sha(out/"windows.csv")))


if __name__=="__main__":
    main()
