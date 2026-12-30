#!/usr/bin/env python3
"""Check the new cohort, paired profiles, traces and deterministic replay; summarize all windows."""
import argparse
import csv
import gzip
import importlib.util
import json
import statistics
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from ai_cluster_agent.release_inputs import load_complete_jobs
from ai_cluster_agent.release_opportunities import audit_trace, check
from ai_cluster_agent.release_scale import (POLICIES, PREVIOUS, PROFILE, SIZES, SCENARIOS,
    checked_json, load_development, previous_inputs, profiles, sha, write_json)


def verify_inputs(root, data):
    frozen = root / "frozen"
    old, seen = previous_inputs()
    info = json.loads((frozen/"audit.json").read_text())
    for name, src in old["source_hashes"].items():
        check(sha(data/f"pai_{name}_table.csv") == src["sha256"], "source mismatch")
    for path in frozen.iterdir():
        check(sha(path) == sha(root/"refrozen"/path.name), "non-reproducible input")
    strict, stats = load_complete_jobs(data)
    check(stats == info["strict_audit"] == old["strict_audit"], "source counts mismatch")
    last = Decimal(old["splits"]["test"]["last_arrival"])
    for name, size in SIZES.items():
        block = checked_json(frozen/f"{name}.json", info["splits"][name]["sha256"])
        check(len(block) == size and block == [r for r in strict if Decimal(r["arrival_raw"]) > last][:size],
              "nonconsecutive selection or modified requests")
        ids = {r["job_id"] for r in block}
        check(len(ids) == size and not ids.intersection(seen), "split overlap")
        seen.update(ids)
        last = Decimal(block[-1]["arrival_raw"])
    return json.loads((frozen/"development.json").read_text())


def window_record(name, index, jobs, result):
    counts = audit_trace(jobs, result)
    if result["policy"] != "inherit":
        for key in ("different_actions", "joint_actions", "different_from_inherit"):
            counts.setdefault(key, 0)
    metrics = result["metrics"]
    jct = statistics.mean(j["jct_us"] for j in result["jobs"])
    check(abs(jct - metrics["mean_jct_us"]) < 1e-8, "mean JCT mismatch")
    return dict(scenario=name, window=index, policy=result["policy"], jobs=len(jobs),
                mean_jct_us=jct, mean_waiting_us=metrics["mean_waiting_us"],
                rollout_attempts=metrics["rollout_attempts"], rollout_events=metrics["rollout_events"],
                **counts)


def summarize(rows):
    totals = {k: sum(row.get(k, 0) for row in rows) for k in (
        "jobs", "decisions", "multi_ready", "joint_ready", "unique_ready_groups", "different_actions",
        "joint_actions", "different_from_inherit", "aged", "fallbacks", "arrived_by_first_send",
        "rollout_attempts", "rollout_events")}
    if rows[0]["policy"] == "inherit":
        for k in ("different_actions", "joint_actions", "different_from_inherit"):
            totals.pop(k)
    return dict(**totals, windows=len(rows), windows_with_choice=sum(r["multi_ready"] > 0 for r in rows),
                multi_ready_pct=100*totals["multi_ready"]/totals["decisions"],
                multi_ready_per_100_jobs=100*totals["multi_ready"]/totals["jobs"],
                mean_jct_us=statistics.mean(r["mean_jct_us"] for r in rows),
                mean_waiting_us=statistics.mean(r["mean_waiting_us"] for r in rows))


def verify(root, data):
    dev = verify_inputs(root, data)
    spec = importlib.util.spec_from_file_location("profile", PROFILE)
    profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile)
    frozen, primary, replay = root/"frozen", root/"primary", root/"replay"
    trace = checked_json(primary/"traces.json", sha(replay/"traces.json"))
    check(trace["split"] == "development" and trace["manifest_sha256"] == sha(frozen/"audit.json")
          and trace["benchmark_sha256"] == sha(Path("scripts/benchmark-release-scale.py")), "wrong run")
    rows = defaultdict(list)
    base = {width: profiles(dev, width, 1, profile.synthetic_job) for width in (24,48)}
    for name, index, jobs in load_development(frozen):
        width, factor = SCENARIOS[name]
        for actual, original in zip(jobs, base[width][index]):
            check(vars(actual) == {**vars(original), "input_bytes_per_rank": factor*original.input_bytes_per_rank},
                  "non-paired workload")
        filename = f"{name}-{index:03}.json.gz"
        check(sha(primary/filename) == sha(replay/filename) == trace["files"][filename], "trace mismatch")
        with gzip.open(primary/filename) as f:
            payload = json.load(f)
        runs = payload["runs"]
        check((payload["scenario"], payload["window"]) == (name,index)
              and tuple(runs) == POLICIES, "wrong window or policies")
        for policy, result in runs.items():
            check(policy == result["policy"], "wrong policy")
            record = window_record(name, index, jobs, result)
            if policy == "release_set":
                changes = [a["start_us"]-b["start_us"]
                           for a,b in zip(result["jobs"], runs["inherit"]["jobs"])]
                record.update(earlier_starts=sum(d < -1e-8 for d in changes),
                              later_starts=sum(d > 1e-8 for d in changes),
                              differs_from_search_all=int(result["events"] != runs["search_all"]["events"]))
            rows[name,policy].append(record)
    records = [r for group in rows.values() for r in group]
    check(len(records) == len(POLICIES)*len(trace["files"]), "trace count mismatch")
    summary = {name: {p: summarize(rows[name,p]) for p in POLICIES} for name in SCENARIOS}
    for name, block in summary.items():
        diffs = [a["mean_jct_us"]-b["mean_jct_us"]
                 for a,b in zip(rows[name,"release_set"], rows[name,"inherit"])]
        block["paired_release_minus_inherit_us"] = statistics.mean(diffs)
        for key in ("earlier_starts", "later_starts", "differs_from_search_all"):
            block[key] = sum(r[key] for r in rows[name,"release_set"])
        block["lower_equal_higher"] = [sum(x < -1e-8 for x in diffs), sum(abs(x) <= 1e-8 for x in diffs),
                                       sum(x > 1e-8 for x in diffs)]
    # Prior reference is audited separately and does not enter the new sample.
    old = json.loads(Path("runs/release-fair-20261117/development-optimized-v2.json").read_text())
    old_dev = checked_json(PREVIOUS/"development.json", old["input_sha256"])
    history = [window_record("history", i, jobs, old["windows"][i]["runs"]["release_set"])
               for i,jobs in enumerate(profiles(old_dev, 24, 1, profile.synthetic_job))]
    check(len(history) == 4 and summarize(history)["multi_ready"] == 22, "history mismatch")
    return records, dict(checked_policy_windows=len(records), checked_decisions=sum(r["decisions"] for r in records),
        checked_distinct_inputs=sum(SIZES.values()), verified_holdouts_input_only=True, identical_replay=True,
        historical_release_set=summarize(history), new_first_96_release_set=summarize(rows["w24-x1","release_set"][:4]),
        scenarios=summary, audit_code_sha256={str(p):sha(p) for p in (
            Path(__file__), Path("src/ai_cluster_agent/release_opportunities.py"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/cluster-trace-gpu-v2020"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    records, report = verify(args.root, args.data)
    args.output.mkdir(parents=True)
    write_json(args.output/"verification.json", report)
    with (args.output/"windows.csv").open("x", newline="") as stream:
        keys = list(dict.fromkeys(k for row in records for k in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(report, indent=2))
