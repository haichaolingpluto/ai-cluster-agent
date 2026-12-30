"""Replay step 28, independently check each action and sample the Python oracle."""
import argparse
import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from statistics import median

from ai_cluster_agent.release_attribution import (INPUT_SHA, active_ids, fixed_pools, ordinary_orders)
from ai_cluster_agent.release_budget import (BUDGETS, CAPACITIES, P, REPEATS, VARIANTS,
    BudgetEngine, Projection, inputs)
from ai_cluster_agent.release_opportunities import audit_trace, check
from ai_cluster_agent.release_scale import checked_json, sha, write_json
from ai_cluster_agent.release_search import Engine

PREVIOUS = Path("runs/release-attribution-step27/primary")
TRACE_SHA = "31db53761a2be8693f697e7b5d4cddf8dcf26f42ddbecfdfd815625219f5bf40"
HISTORY = {"rscs_13": "release_set", "inherit": "inherit", "shortest": "shortest",
           **{f"{m}_{b}": f"{m}_{b}" for m in ("plain", "owners", "guided") for b in (3, 5, 13)}}


def reference_orders(snap, groups, mode, cap):
    active = active_ids(snap)
    if mode in ("rscs", "skip"):
        release = [()]
        for group in groups[:P["k"]]:
            if 1 <= len(group) <= P["l"]:
                for order in permutations(sorted(group)):
                    if order not in release:
                        release.append(order)
        return release[:len(ordinary_orders(active, cap))]
    if mode == "reverse":
        return sorted(ordinary_orders(active[::-1], cap), key=lambda o: (len(o), o))
    return fixed_pools(snap, cap, singles_only=mode == "owners")[
        "search_all" if mode == "plain" else "release_set"]


def audit_choice(row, sender, ready):
    snap = row["snapshot"]
    jobs, owners = snap["jobs"], snap["owners"]
    check(row["since"] == ready, "incorrect readiness")
    check(list(jobs) == sorted(jobs, key=lambda i: (jobs[i]["arrival_us"], i)), "arrival order")
    groups = [{owners[g] for g in s["placement"] if g in owners}
              for s in jobs.values() if s["phase"] == "queued"]
    check(all(groups), "feasible queued job")
    overdue = [i for i in ready if snap["time_us"] - ready[i] >= P["max_wait"]]
    def shortest(ids):
        return min(ids, key=lambda i: (jobs[i]["remaining_bytes"], i))
    base = shortest(ready)
    expected = base
    mode, _, budget = row["policy"].partition("_")
    orders, costs = [], row["costs"]
    if overdue:
        reason = "aged"
        expected = min(overdue, key=lambda i: (ready[i], i))
    elif len(ready) == 1:
        reason = "single"
    elif not budget:
        reason = "simple"
        if mode == "inherit":
            expected = next((shortest(g.intersection(ready)) for g in groups
                             if g.intersection(ready)), base)
    else:
        orders = reference_orders(snap, groups, mode, int(budget))
        actions = [next((i for i in o if i in ready), base) for o in orders]
        if len(orders) == 1:
            reason = "empty"
        elif mode == "skip" and len(set(actions)) == 1:
            reason = "same"
        else:
            reason = "scored"
            check(len(costs) == len(orders), "truncated scores")
            expected = actions[min(range(len(costs)), key=costs.__getitem__)]
    check(row["reason"] == reason and list(row["orders"]) == orders, "wrong pool/skip")
    check(expected == sender and bool(costs) == (reason == "scored"), "action mismatch")
    return Counter(decisions=1, multi_ready=int(len(ready) > 1), aged=int(bool(overdue)),
                   skipped_same=int(reason == "same"), baseline_only=int(reason == "empty"),
                   scored=int(bool(costs)), evaluations=len(costs))


class Replay(BudgetEngine):
    """Reference Python forecasts at three spread-out decision points per search trace."""
    def choose(self):
        ordinal = len(self.decisions)
        sender = super().choose()
        if ordinal in self.sample:
            orders, costs = self.decisions[-1][-2:]
            for order, score in zip(orders, costs):
                check(Engine.rollout(self, order) == score, "native / reference projection differs")
                self.checked += 1
        return sender


def verify_window(args):
    folder, capacity, index, jobs, digest, old_digest = args
    path = folder/f"gpu{capacity:02}-{index:03}.json.gz"
    check(sha(path) == digest, "changed data")
    with gzip.open(path) as f:
        data = json.load(f)
    check((data["capacity"], data["window"]) == (capacity, index), "incorrect group")
    check(len(data["schedule"]) == REPEATS and all(sorted(s) == sorted(VARIANTS)
          for s in data["schedule"]), "missing timing trial")
    if capacity == 8:
        path = PREVIOUS/f"w48-x1-{index:03}.json.gz"
        check(sha(path) == old_digest, "changed historical evidence")
        with gzip.open(path) as f:
            previous = json.load(f)["runs"]
    project = Projection(folder/"projection.so")
    rows, totals = [], Counter()
    for variant in reversed(VARIANTS):
        orig = data["runs"][variant]
        replay = Replay(jobs, capacity, variant, project, audit=True)
        replay.checked, replay.sample = 0, set()
        if variant in ("rscs_13", "plain_13"):
            positions = [k for k, d in enumerate(orig["decisions"]) if d[4]]
            if positions:
                replay.sample = {positions[0], positions[len(positions)//2], positions[-1]}
        fresh = replay.run()
        for k in ("metrics", "events", "jobs", "policy"):
            check(fresh[k] == orig[k], "changed simulation")
        check(json.loads(json.dumps(fresh["decisions"])) == orig["decisions"], "changed forecasts")
        counts = audit_trace(jobs, fresh, decision_check=audit_choice)
        check(counts["evaluations"] == fresh["metrics"]["candidate_evaluations"], "wrong work")
        totals.update(windows=1, decisions=counts["decisions"], evaluations=counts["evaluations"],
                      python_scores=replay.checked, completions=len(jobs))
        if capacity == 8 and variant in HISTORY:
            ref = previous[HISTORY[variant]]
            check(all(fresh[k] == ref[k] for k in ("jobs", "events")), "step 27 changed")
            totals["historical_matches"] += 1
        if variant.startswith("skip_"):
            other = data["runs"][variant.replace("skip_", "rscs_")]
            check(all(fresh[k] == other[k] for k in ("events", "jobs")), "unsafe pruning")
            totals["pruning_matches"] += 1
        peak = used = 0
        for e in fresh["events"]:
            if e["event"] in ("admit", "release"):
                size = len(replay.jobs[e["job"]].placement)
                used += size if e["event"] == "admit" else -size
                peak = max(peak, used)
        check(used == 0 and peak <= capacity, "invalid occupancy")
        times = data["timing_wall_cpu_ns"][variant]
        check(len(times) == REPEATS and all(len(t) == counts["decisions"] and
              all(cpu > 0 and wall > 0 for wall, cpu in t) for t in times), "invalid timing")
        wall_ms, cpu_ms = [[sum(pair[k] for pair in trial)/1e6 for trial in times] for k in (0, 1)]
        rows.append(dict(gpu=capacity, window=index, variant=variant, cpu=data["cpu"], peak_gpu=peak,
                         **counts, mean_jct_us=fresh["metrics"]["mean_jct_us"],
                         mean_wait_us=fresh["metrics"]["mean_waiting_us"],
                         wall_ms=median(wall_ms), cpu_ms=median(cpu_ms),
                         **{f"wall_ms_{k+1}": x for k, x in enumerate(wall_ms)},
                         **{f"cpu_ms_{k+1}": x for k, x in enumerate(cpu_ms)}))
    return rows, totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    folder, out = args.input, args.output
    manifest = json.loads((folder/"traces.json").read_text())
    protocol = checked_json(folder/"protocol.json", manifest["protocol"])
    for path, digest in protocol["code"].items():
        check(sha(Path(path)) == digest, "benchmark code changed")
    check(protocol["inputs"] == INPUT_SHA and protocol["split"] == "development"
          and protocol["budgets"] == list(BUDGETS) and protocol["variants"] == list(VARIANTS)
          and protocol["capacities"] == list(CAPACITIES) and protocol["repeats"] == REPEATS
          and protocol["parameters_except_capacity_and_cap"] == P
          and sha(folder/"projection.so") == protocol["library"], "protocol mismatch")
    items = list(inputs())
    frozen = checked_json(folder/"development.json", protocol["development"])
    expected = [dict(capacity=c, window=i, jobs=[asdict(j) for j in js]) for c, i, js in items]
    check(frozen == json.loads(json.dumps(expected)), "changed input")
    prior = checked_json(PREVIOUS/"traces.json", TRACE_SHA)["files"]
    work = [(folder, c, i, js, manifest["files"][f"gpu{c:02}-{i:03}.json.gz"],
             prior[f"w48-x1-{i:03}.json.gz"]) for c, i, js in items]
    rows, totals = [], Counter()
    out.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, (block, counts) in enumerate(pool.map(verify_window, work)):
            rows.extend(block)
            totals.update(counts)
            print(n + 1, counts, flush=True)
    check(len(rows) == 60 * len(VARIANTS), "incomplete matrix")
    with (out/"windows.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"verification.json", dict(totals=totals, historical_reference=TRACE_SHA,
               traces_sha256=sha(folder/"traces.json"), windows_sha256=sha(out/"windows.csv"),
               verifier=sha(Path(__file__)), audit=sha(Path("src/ai_cluster_agent/release_opportunities.py"))))


if __name__ == "__main__":
    main()
