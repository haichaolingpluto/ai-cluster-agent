"""Reconstruct each observation and budget. Re-score without the optimized caches."""
import argparse
import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from ai_cluster_agent.release_adaptive import (CALIBRATION_SHA, PRIMARY, REFERENCES, RULES,
                                               TOLERANCE_PCT, VARIANTS, controller)
from ai_cluster_agent.release_budget import P, Projection, candidates, inputs
from ai_cluster_agent.release_cost import TimedProjection, verify
from ai_cluster_agent.release_opportunities import check, audit_trace
from ai_cluster_agent.release_scale import checked_json, sha, write_json

OLD = Path("runs/release-budget-step28/primary")


def validate_choice(row, sender, ready, coefficient, project):
    snap, budget = row["snapshot"], row["record"]
    states = snap["jobs"]
    mode, label = row["policy"].split("_")
    check(ready == row["since"] and list(states) == sorted(states, key=lambda i:
          (states[i]["arrival_us"],i)), "readiness or arrival order")
    check(all(any(g in snap["owners"] for g in s["placement"]) for s in states.values()
              if s["phase"] == "queued"), "feasible job left waiting")
    overdue = [i for i in ready if snap["time_us"]-ready[i] >= P["max_wait"]]
    orders, costs = row["orders"], row["costs"]
    base = min(ready, key=lambda i: (states[i]["remaining_bytes"], i))
    counts = Counter(decisions=1, multi_ready=int(len(ready)>1), aged=int(bool(overdue)),
                     calls=int(bool(costs)), scores=len(costs), cap_sum=0, selected=0,
                     skipped_same=int(row["reason"]=="same"), high_scores=0, low_scores=0)
    if overdue or len(ready) == 1:
        expected = min(overdue, key=lambda i: (ready[i],i)) if overdue else base
        check(not orders and not costs and budget is None and sender == expected and
              row["reason"] == ("aged" if overdue else "single"), "forced action")
        return counts
    n = len(states)
    blocks = sum(-(-x["remaining_bytes"] // P["chunk_bytes"]) for x in states.values())
    computes = n - sum(x["phase"] in ("post","ready") for x in states.values())
    cost_ns = (coefficient*n*(n+blocks+computes)+9)//10
    if label in RULES:
        target, floor, ceiling = RULES[label]
        cap = max([floor]+[k for k in range(floor,ceiling+1) if k*cost_ns <= target*1000])
        check(budget == (n, blocks, computes, cost_ns, cap), "wrong dynamic limit")
    else:
        cap = int(label)
        check(budget is None, "unexpected adaptive state")
    check(orders == candidates(snap, mode, cap) and len(orders) <= cap, "wrong prefix or stale cache")
    choices = [next((i for i in o if i in ready), base) for o in orders]
    native_ns = 0
    if len(set(choices)) == 1:
        check(sender == base and not costs and
              row["reason"] == ("empty" if len(orders)==1 else "same"), "unsafe skip")
    else:
        check(row["reason"] == "scored" and costs == project(snap, ready, orders),
              "uncached score mismatch")
        native_ns = project.end-project.start
        check(choices[min(range(len(costs)), key=costs.__getitem__)] == sender, "wrong choice")
    row["diagnostics"] = (n,blocks,computes,cost_ns,cap,len(orders),len(costs),native_ns)
    counts.update(cap_sum=cap, selected=1, high_scores=len(costs) if n>24 else 0,
                  low_scores=len(costs) if n<=24 else 0)
    return counts


def run(item):
    folder, c, i, jobs, expected, prior, coefficient, repeats = item
    path = folder/f"gpu{c:02}-{i:03}.json.gz"
    old = OLD/f"gpu{c:02}-{i:03}.json.gz"
    check(sha(path) == expected and sha(old) == prior, "trace changed")
    with gzip.open(path) as f:
        data = json.load(f)
    with gzip.open(old) as f:
        previous = json.load(f)["runs"]
    check((data["gpu"],data["window"]) == (c,i) and len(data["schedule"])==repeats
          and all(sorted(x) == sorted(VARIANTS) for x in data["schedule"]), "trial grid")
    control = Projection(OLD/"projection.so")
    probe = TimedProjection(OLD/"projection.so")
    totals, rows, diagnostics = Counter(), [], []
    for variant in reversed(VARIANTS):
        engine = controller(jobs, c, variant, control, coefficient)
        engine.capture = True
        fresh = engine.run()
        audit = fresh.pop("audit")
        check(json.loads(json.dumps(fresh)) == data["runs"][variant], "replay mismatch")
        if variant in previous:
            verify(fresh, previous[variant], jobs)
            totals["fixed_history_matches"] += 1
        for row, budget in zip(audit, fresh.get("budgets", [None]*len(audit)), strict=True):
            row["record"] = budget
        counts = audit_trace(jobs, dict(fresh, audit=audit),
                             lambda row, sender, ready: validate_choice(row,sender,ready,
                                                                       coefficient,probe))
        check(counts["scores"] == fresh["metrics"]["candidate_evaluations"], "score count")
        for ordinal, row in enumerate(audit):
            if "diagnostics" in row:
                diagnostics.append((c,i,variant,ordinal,*row["diagnostics"]))
        times = data["timing_ns"][variant]
        check(len(times)==repeats and all(len(t)==len(audit) and all(x>0 and y>0 for x,y in t)
              for t in times), "missing timing")
        wall, thread = [[sum(x[k] for x in t)/1e6 for t in times] for k in (0,1)]
        rows.append(dict(gpu=c, window=i, variant=variant, cpu=data["cpu"], **counts,
                        mean_jct_us=fresh["metrics"]["mean_jct_us"],
                        mean_wait_us=fresh["metrics"]["mean_waiting_us"],
                        wall_ms=median(wall), cpu_ms=median(thread),
                        **{f"wall_ms_{k}":x for k,x in enumerate(wall)}))
        totals.update(windows=1, decisions=counts["decisions"], scores=counts["scores"],
                      adaptive_choices=counts["selected"] if variant not in previous else 0,
                      completions=len(jobs))
    return rows, diagnostics, totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    folder, out = args.input, args.output
    manifest = json.loads((folder/"traces.json").read_text())
    protocol = checked_json(folder/"protocol.json", manifest["protocol"])
    check(all(sha(Path(p))==h for p,h in protocol["code"].items()), "changed experiment code")
    calibration = checked_json(folder.parent/"calibration.json", CALIBRATION_SHA)
    check(protocol["calibration"] == CALIBRATION_SHA and
          calibration["tenth_ns"] == protocol["tenth_ns"] and
          calibration["library"] == sha(OLD/"projection.so") and
          protocol["split"] == "development" and protocol["variants"] == list(VARIANTS) and
          protocol["rules"] == {k:list(v) for k,v in RULES.items()} and
          protocol["primary"] == PRIMARY and protocol["references"] == list(REFERENCES)
          and protocol["tolerance_pct"] == TOLERANCE_PCT, "protocol changed")
    previous = checked_json(OLD/"traces.json", protocol["fixed_traces"])["files"]
    work = []
    for c,i,jobs in inputs():
        name = f"gpu{c:02}-{i:03}.json.gz"
        work.append((folder,c,i,jobs,manifest["files"][name],previous[name],
                     calibration["tenth_ns"],protocol["rounds"]))
    out.mkdir(parents=True)
    totals, windows = Counter(), []
    with (out/"choices.csv").open("x") as stream, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.writer(stream)
        writer.writerow(["gpu","window","variant","ordinal","unfinished","blocks","computes",
                         "estimate_ns","cap","pool","scores","replay_native_ns"])
        for k,(block, details, counts) in enumerate(pool.map(run, work)):
            totals.update(counts)
            windows.extend(block)
            writer.writerows(details)
            print(k+1, counts, flush=True)
    check(len(windows) == 60*len(VARIANTS) and totals["fixed_history_matches"] == 60*14,
          "missing comparisons")
    with (out/"windows.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=windows[0])
        writer.writeheader()
        writer.writerows(windows)
    write_json(out/"verification.json", dict(totals=totals, traces=sha(folder/"traces.json"),
              windows=sha(out/"windows.csv"), choices=sha(out/"choices.csv"), verifier=sha(Path(__file__)),
              audit=sha(Path("src/ai_cluster_agent/release_opportunities.py"))))


if __name__ == "__main__":
    main()
