#!/usr/bin/env python3
"""Step25: fixed jobs, fixed policies, arrival factors predeclared in START_HERE."""
import argparse
import hashlib
import importlib.util
import json
import statistics
from dataclasses import asdict
from pathlib import Path

from ai_cluster_agent.arrival_sensitivity import ArrivalFairEngine, ArrivalOneStepEngine, scale_arrivals

FACTORS = (1, 100, 1000, 10000)
POLICIES = ("shortest", "gpu_release", "inherit", "release_set", "search_all",
            "one_step_shortest_unguided", "one_step_inherit_unguided")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("runs/release-input-audit-20261117/frozen"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite evidence")
    scripts = Path(__file__).parent
    bench = module("fair_benchmark", scripts/"benchmark-release-fair.py")
    profile = module("synthetic_profile", scripts/"benchmark-release-search.py")
    rows, manifest = bench.load_development(args.inputs)
    references = {"fair": Path("runs/release-fair-20261117/development-optimized-v2.json"),
                  "one_step": Path("runs/release-one-step-20261118/development-final.json")}
    prior = {k: json.loads(p.read_text()) for k,p in references.items()}
    for data in prior.values():
        if data["split"] != "development" or data["input_sha256"] != sha(args.inputs/"development.json"):
            raise ValueError("reference input mismatch")
    for path in (Path("src/ai_cluster_agent/release_search.py"), Path("src/ai_cluster_agent/release_fair.py"),
                 Path("src/ai_cluster_agent/release_one_step.py")):
        if sha(path) != prior["one_step"]["code_sha256"][str(path)]:
            raise ValueError("frozen strategy changed: "+str(path))
    if sha(scripts/"benchmark-release-search.py") != manifest["generator_hashes"]["scripts/benchmark-release-search.py"]:
        raise ValueError("profile changed")
    windows = []
    for offset in range(0,96,24):
        block = rows[offset:offset+24]
        jobs = [profile.synthetic_job((float(r["arrival_raw"]), r["job_id"], r["total_gpus"]),
                                     float(block[0]["arrival_raw"]), 8) for r in block]
        window = {"window": offset//24, "base_jobs": [asdict(j) for j in jobs], "factors": {}}
        for factor in FACTORS:
            workload = scale_arrivals(jobs, factor)
            runs = {}
            for policy in POLICIES:
                common = dict(capacity=8, bandwidth=4096, chunk_bytes=16384, latency=.5,
                              max_wait=250, event_budget=200000, record=True)
                if policy.startswith("one_step_"):
                    engine = ArrivalOneStepEngine(workload, continuation=policy.split("_")[2],
                        guidance="unguided", action_budget=4, rollout_event_budget=200000, epsilon=0, **common)
                else:
                    engine = ArrivalFairEngine(workload, policy=policy, k=6, l=2, epsilon=0,
                        rollout_budget=13, rollout_event_budget=200000, skip_forced=True, **common)
                result = engine.run()
                if factor == 1:
                    old = (prior["one_step"]["windows"][offset//24]["variants"]["original"][policy]
                           if policy.startswith("one_step_") else prior["fair"]["windows"][offset//24]["runs"][policy])
                    if result["events"] != old["events"] or result["jobs"] != old["jobs"]:
                        raise AssertionError("factor1 replay changed actual events or completions")
                result["metrics"].update(profile.compact(result))
                runs[policy] = result
            window["factors"][str(factor)] = {"jobs": [asdict(j) for j in workload], "runs": runs}
        windows.append(window)
    summary = {}
    for factor in FACTORS:
        key = str(factor)
        metrics = {p: {m: statistics.mean(w["factors"][key]["runs"][p]["metrics"][m] for w in windows)
                       for m in windows[0]["factors"][key]["runs"][p]["metrics"]} for p in POLICIES}
        opportunities = {p: {m: sum(w["factors"][key]["runs"][p]["arrival_metrics"][m] for w in windows)
                            for m in ("decisions", "single_ready", "multiple_ready", "multi_owner", "multi_ready_owner", "decisions_with_future_arrivals", "arrived_by_first_send")}
                         for p in POLICIES}
        differences = {p: [w["factors"][key]["runs"][p]["metrics"]["mean_jct_us"]-
                           w["factors"][key]["runs"]["inherit"]["metrics"]["mean_jct_us"] for w in windows]
                       for p in POLICIES if p != "inherit"}
        summary[key] = {"mean_metrics": metrics, "opportunity_totals": opportunities,
                        "paired_window_jct_minus_inherit": differences,
                        "descriptive_ci": {p: profile.bootstrap_ci(v) for p,v in differences.items()}}
    code_paths = (Path(__file__), Path("src/ai_cluster_agent/arrival_sensitivity.py"),
                  Path("src/ai_cluster_agent/release_search.py"), Path("src/ai_cluster_agent/release_fair.py"),
                  Path("src/ai_cluster_agent/release_one_step.py"), scripts/"benchmark-release-fair.py", scripts/"benchmark-release-search.py")
    output = {"schema_version": 1, "split": "development", "input_sha256": sha(args.inputs/"development.json"),
              "reference_sha256": {k: sha(p) for k,p in references.items()}, "factors": list(FACTORS),
              "policies": list(POLICIES), "summary": summary, "windows": windows,
              "protocol": {"only_changed_field": "arrival_us := base arrival_us * factor; base first arrival = 0",
                           "fixed_model": {"capacity": 8, "bandwidth": 4096, "chunk_bytes": 16384, "latency_us": .5, "max_wait_us": 250},
                           "fixed_policies": "Fair k6/l2/epsilon0/budget13; OneStep action_budget4/epsilon0; same200000 iteration limits and aging. Both modes include diagnostic double evaluation; budgets/action semantics differ between modes.",
                           "offline_observation_audit": "post-choice metrics only; simulator future count never feeds selection",
                           "limits": "same96 development jobs and4 windows across4 factors, NOT independent samples; synthetic timing and virtual placement; no validation/test metrics, hardware calibration, prediction retuning, or simulator linkage",
                           "statistics": "four paired windows per factor; descriptive bootstrap seed20261105 samples2000; do not pool factors as independent evidence"},
              "checks": {"factor1_complete_event_replay": True},
              "code_sha256": {str(p): sha(p) for p in code_paths}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"summary": summary, "checks": output["checks"]}, indent=2))


if __name__ == "__main__":
    main()
