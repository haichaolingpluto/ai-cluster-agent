#!/usr/bin/env python3
"""Audit candidate pools and realized paired window contrasts, offline only."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import statistics as stats
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ai_cluster_agent.release_attribution import (CAPS, INPUT_SHA, PRIOR, SOURCE, TRACE_SHA,
    VARIANTS, tasks, trace_manifest)
from ai_cluster_agent.release_opportunities import check, audit_trace
from ai_cluster_agent.release_scale import SCENARIOS, checked_json, sha, write_json

RESAMPLES = 10000
SEED = 27001
TOL = 1e-8


def expected_orders(snapshot, variant):
    """Reconstruct from recorded observations, independently of the benchmark generator."""
    states = snapshot["jobs"]
    active = sorted(i for i,s in states.items() if s["phase"] != "queued" and s["remaining_bytes"])
    ordinary = [()] + [(i,) for i in active] + [(i,j) for i in active for j in active if i != j]
    q = sorted((s["arrival_us"],i) for i,s in states.items() if s["phase"] == "queued")
    by_gpu = {int(g):i for g,i in snapshot["owners"].items()}
    groups = [sorted({by_gpu[g] for g in states[i]["placement"] if g in by_gpu}) for _,i in q[:6]]
    orders = [()]
    dynamic = variant in PRIOR or variant.startswith("rotate_")
    for group in groups:
        if len(group) not in (1,2):
            continue
        if not dynamic:
            group = [i for i in group if i in active]
        if variant.startswith("owners_"):
            choices = [(i,) for i in group]
        else:
            choices = [tuple(group), tuple(reversed(group))]
        for order in choices:
            if order not in orders:
                orders.append(order)
    if dynamic:
        budget = min(len(ordinary), len(orders), 13)
        orders = orders[:budget]
        if variant.startswith("rotate_"):
            offset = 1 if variant == "rotate_left" else -1
            def remap(i):
                return active[(active.index(i)+offset) % len(active)] if i in active else i
            orders = [tuple(map(remap, order)) for order in orders]
    else:
        budget = min(len(ordinary), int(variant.split("_")[1]))
        orders.extend(o for o in ordinary if o not in orders)
        orders = [o for o in ordinary if o in orders[:budget]]
    return {"release_set":orders, "search_all":ordinary[:budget]}


def audit_pools(result, variant):
    totals = Counter(scored=0, candidate_set_changes=0, first_action_changes=0,
                     objective_tie_switches=0, selected_pool_evaluations=0,
                     selected_pool_events=0, shared_scores=0)
    for row in result["audit"]:
        snap = row["snapshot"]
        ready = {i:s["remaining_bytes"] for i,s in snap["jobs"].items() if s["phase"] == "ready"}
        if len(ready) < 2 or row["aged"] or variant in ("inherit", "shortest"):
            check(not row["pools"], "unexpected search")
            continue
        expected = expected_orders(snap, variant)
        if len(expected["search_all"]) == 1:
            check(not row["pools"] and row["skip_reason"] == "baseline_only", "invalid skip")
            continue
        check(set(row["pools"]) == set(expected) and not row["fallback"], "missing pool")
        base = min(ready, key=lambda i:(ready[i],i))
        best, actions, costs = {}, {}, {}
        for name, orders in expected.items():
            pool = row["pools"][name]
            scores = pool["scores"]
            check([tuple(s["order"]) for s in scores] == orders
                  and len(orders) == len(set(orders)) == pool["attempts"], "wrong candidates or budget")
            check(all(math.isfinite(s["cost"]) for s in scores), "invalid cost")
            costs[name] = {tuple(s["order"]):s["cost"] for s in scores}
            best[name] = min(scores, key=lambda s:s["cost"])
            actions[name] = next((i for i in best[name]["order"] if i in ready), base)
        a, b = "release_set", "search_all"
        common = costs[a].keys() & costs[b].keys()
        check(all(costs[a][o] == costs[b][o] for o in common), "inconsistent prediction")
        check(len(costs[a]) == len(costs[b]), "unequal budgets")
        totals["shared_scores"] += len(common)
        totals["scored"] += 1
        selected = row["pools"][result["policy"]]
        totals["selected_pool_evaluations"] += selected["attempts"]
        totals["selected_pool_events"] += selected["events"]
        totals["candidate_set_changes"] += costs[a].keys() != costs[b].keys()
        totals["first_action_changes"] += actions[a] != actions[b]
        totals["objective_tie_switches"] += (actions[a] != actions[b] and best[a]["cost"] == best[b]["cost"])
    check(totals["selected_pool_evaluations"]*2 == result["metrics"]["rollout_attempts"],
          "inconsistent work counts")
    return totals


def check_window(item):
    root, task, digest, past_digest = item
    name, index, jobs = task
    filename = f"{name}-{index:03}.json.gz"
    path, oldpath = root/"primary"/filename, SOURCE/"primary"/filename
    check(sha(path) == sha(root/"replay"/filename) == digest, "reverse replay changed")
    check(sha(oldpath) == past_digest, "history mismatch")
    with gzip.open(path) as f:
        data = json.load(f)
    with gzip.open(oldpath) as f:
        old = json.load(f)["runs"]
    runs = data["runs"]
    check((data["scenario"],data["window"]) == (name,index) and tuple(runs) == VARIANTS, "wrong inputs")
    check(all(runs[v] == old[v] for v in PRIOR), "historical behavior changed")
    rows = []
    for variant, result in runs.items():
        expected = variant if variant in PRIOR+("shortest",) else (
            "search_all" if variant.startswith("plain_") else "release_set")
        check(result["policy"] == expected, "wrong controller")
        decisions = audit_trace(jobs, result)
        diagnostics = audit_pools(result, variant)
        jct = stats.mean(r["finish_us"]-r["arrival_us"] for r in result["jobs"])
        wait = stats.mean(r["start_us"]-r["arrival_us"] for r in result["jobs"])
        check(abs(jct-result["metrics"]["mean_jct_us"]) < TOL and
              abs(wait-result["metrics"]["mean_waiting_us"]) < TOL, "completion mismatch")
        rows.append(dict(scenario=name, window=index, variant=variant, mean_jct_us=jct,
                         mean_wait_us=wait, event_trace_digest=hashlib.sha256(
                             json.dumps(result["events"], separators=(",",":")).encode()).hexdigest(),
                         decisions=decisions["decisions"], multi_ready=decisions["multi_ready"],
                         aged=decisions["aged"], fallbacks=decisions["fallbacks"], **diagnostics))
    return rows


def paired(a, b, draws):
    """Positive values are savings of target b over reference a."""
    check([r["window"] for r in a] == [r["window"] for r in b], "unpaired windows")
    diff = [x["mean_jct_us"]-y["mean_jct_us"] for x,y in zip(a,b)]
    n = len(diff)
    means = sorted(sum(diff[i] for i in indices)/n for indices in draws)
    loo = [(sum(diff)-x)/(n-1) for x in diff]
    wins, losses = sum(x>TOL for x in diff), sum(x < -TOL for x in diff)
    return dict(saved_us=stats.mean(diff), saved_pct=100*stats.mean(diff)/stats.mean(r["mean_jct_us"] for r in a),
                median_us=stats.median(diff), descriptive_bootstrap95_us=[means[len(means)//40],means[-len(means)//40-1]],
                leave_one_out_range_us=[min(loo),max(loo)], wins_ties_losses=[wins,n-wins-losses,losses],
                different_traces=sum(x["event_trace_digest"] != y["event_trace_digest"] for x,y in zip(a,b)),
                per_window_us=diff)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["variant"]].append(r)
    n = len(groups["inherit"])
    rng = random.Random(SEED)
    draws = [rng.choices(range(n), k=n) for _ in range(RESAMPLES)]
    means = {v:{k:stats.mean(r[k] for r in group) for k in ("mean_jct_us","mean_wait_us")}
             for v,group in groups.items()}
    for v, group in groups.items():
        for key in ("decisions","multi_ready","aged","fallbacks","scored","candidate_set_changes",
                    "first_action_changes","objective_tie_switches","selected_pool_evaluations",
                    "selected_pool_events","shared_scores"):
            means[v][key] = sum(r[key] for r in group)
    contrasts = [("inherit","release_set"), ("inherit","search_all"), ("search_all","release_set"),
                 ("shortest","inherit"), ("shortest","search_all"), ("shortest","release_set"),
                 ("rotate_left","release_set"), ("rotate_right","release_set")]
    for cap in CAPS:
        p, o, g = (f"{mode}_{cap}" for mode in ("plain","owners","guided"))
        contrasts.extend([("shortest",p),("inherit",p),(p,g),(p,o),(o,g),(p,"release_set"),(g,"release_set")])
    pairs = {a+"_to_"+b:paired(groups[a],groups[b],draws) for a,b in contrasts}
    total = pairs["inherit_to_release_set"]["saved_us"]
    generic = pairs["inherit_to_search_all"]["saved_us"]
    extra = pairs["search_all_to_release_set"]["saved_us"]
    check(abs(total-generic-extra) < TOL, "nonadditive differences")
    split = dict(inherit_to_search_us=generic, search_to_rscs_us=extra, total_us=total,
                 descriptive_search_share_pct=100*generic/total if abs(total)>TOL else None)
    return dict(windows=n, means=means, paired=pairs, legacy_path=split)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    root = args.root
    if args.output.exists():
        raise FileExistsError(args.output)
    trace = checked_json(root/"primary"/"traces.json", sha(root/"replay"/"traces.json"))
    check(trace["inputs"] == INPUT_SHA and trace["prior"] == TRACE_SHA and trace["split"] == "development"
          and tuple(trace["variants"]) == VARIANTS, "wrong experiment")
    for path, digest in trace["code_sha256"].items():
        check(sha(Path(path)) == digest, "changed experiment code")
    past, items = trace_manifest(), []
    for task in tasks():
        key = f"{task[0]}-{task[1]:03}.json.gz"
        items.append((root, task, trace["files"][key], past[key]))
    check(len(items)==len(trace["files"])==len(past), "missing windows")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for window in pool.map(check_window, items) for r in window]
    results = {s:summarize([r for r in rows if r["scenario"]==s]) for s in SCENARIOS}
    report = dict(split="development", primary_scenario="w48-x1", bootstrap_seed=SEED, draws=RESAMPLES,
                  policy_windows=len(rows), checked_decisions=sum(r["decisions"] for r in rows),
                  reverse_replay_identical=True, prior_replay_identical=True,
                  verifier_sha256=sha(Path(__file__)), scenarios=results)
    args.output.mkdir(parents=True)
    write_json(args.output/"verification.json", report)
    with (args.output/"windows.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.output/"contrasts.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario","reference_to_target","saved_us","saved_pct","median_us",
                         "p025_us","p975_us","wins","ties","losses","different_traces"])
        for s,block in results.items():
            for label,c in block["paired"].items():
                writer.writerow([s,label,c["saved_us"],c["saved_pct"],c["median_us"],
                                 *c["descriptive_bootstrap95_us"],*c["wins_ties_losses"],c["different_traces"]])
    print(json.dumps({s:result["legacy_path"] for s,result in results.items()}, indent=2))


if __name__ == "__main__":
    main()
