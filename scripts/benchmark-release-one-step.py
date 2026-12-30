#!/usr/bin/env python3
"""Step24 frozen DEVELOPMENT first-chunk/reference-continuation experiment."""
import argparse
import importlib.util
import json
import statistics
from pathlib import Path

from ai_cluster_agent.release_diagnostics import prediction_variant
from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_one_step import OneStepEngine


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("runs/release-input-audit-20261117/frozen"))
    ap.add_argument("--reference", type=Path, default=Path("runs/release-diagnosis-20261117/development-final.json"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite evidence")
    scripts = Path(__file__).parent
    bench = module("fair_benchmark", scripts/"benchmark-release-fair.py")
    legacy = module("legacy_profile", scripts/"benchmark-release-search.py")
    rows, manifest = bench.load_development(args.inputs)
    prior = json.loads(args.reference.read_text())
    if prior["split"] != "development" or prior["input_sha256"] != bench.sha(args.inputs/"development.json"):
        raise ValueError("reference input mismatch")
    for path in (Path("src/ai_cluster_agent/release_fair.py"), Path("src/ai_cluster_agent/release_search.py"),
                 Path("src/ai_cluster_agent/release_diagnostics.py")):
        if bench.sha(path) != prior["code_sha256"][str(path)]:
            raise ValueError("prior implementation changed: " + str(path))
    if bench.sha(scripts/"benchmark-release-search.py") != manifest["generator_hashes"]["scripts/benchmark-release-search.py"]:
        raise ValueError("profile changed")
    variants = ("original", "half_error", "double_error", "constant_compute", "constant_post", "constant_both")
    windows = []
    for start in range(0,96,24):
        block = rows[start:start+24]
        jobs = [legacy.synthetic_job((float(r["arrival_raw"]), r["job_id"], r["total_gpus"]),
                                     float(block[0]["arrival_raw"]), 8) for r in block]
        window = dict(window=start//24, job_ids=[j.id for j in jobs], variants={})
        for variant in variants:
            workload = prediction_variant(jobs, variant)
            common = dict(capacity=8, bandwidth=4096, chunk_bytes=16384, latency=.5,
                          max_wait=250, event_budget=200000, record=True)
            runs = {}
            for policy in ("shortest", "gpu_release", "inherit"):
                result = FairEngine(workload, policy=policy, **common).run()
                old = prior["windows"][start//24]["variants"][variant][policy]
                if result["events"] != old["events"] or result["jobs"] != old["jobs"]:
                    raise AssertionError("simple baseline changed")
                # Simple-policy snapshots were already recorded in step23.
                result.pop("audit")
                runs[policy] = result
            for continuation in ("shortest", "inherit"):
                for guidance in ("unguided", "owner_order"):
                    result = OneStepEngine(workload, continuation=continuation, guidance=guidance,
                                           action_budget=4, rollout_event_budget=200000, epsilon=0, **common).run()
                    runs[result["policy"]] = result
                a,b = [runs["one_step_"+continuation+"_"+g] for g in ("unguided", "owner_order")]
                if a["events"] != b["events"] or a["jobs"] != b["jobs"]:
                    raise AssertionError("enumeration order changed full-domain decision")
            for result in runs.values():
                result["metrics"].update(legacy.compact(result))
            window["variants"][variant] = runs
        windows.append(window)
    summary = {}
    policies = list(windows[0]["variants"]["original"])
    for variant in variants:
        metrics = {p: {k: statistics.mean(w["variants"][variant][p]["metrics"][k] for w in windows)
                       for k in windows[0]["variants"][variant][p]["metrics"]} for p in policies}
        diff = {p: [w["variants"][variant][p]["metrics"]["mean_jct_us"] -
                    w["variants"][variant]["inherit"]["metrics"]["mean_jct_us"] for w in windows]
                for p in policies if p.startswith("one_step_")}
        summary[variant] = {"mean_metrics": metrics, "paired_window_jct_minus_inherit": diff,
                            "descriptive_ci": {p: legacy.bootstrap_ci(v) for p,v in diff.items()},
                            "historical_persistent_order_release_jct": prior["summary"][variant]["mean_jct_us"]["release_set"]}
    output = {"schema_version": 1, "split": "development", "input_sha256": bench.sha(args.inputs/"development.json"),
              "reference_sha256": bench.sha(args.reference), "windows": windows, "summary": summary,
              "protocol": {"action_budget": 4, "rollout_event_budget": 200000, "epsilon": 0., "numeric_tolerance": 1e-8,
                           "references": ["shortest", "inherit"], "guidance": ["unguided", "owner_order"],
                           "selection": "full legal ready domain, reference always included; overflow returns reference, never truncates by waiting groups; both references scored on each searched snapshot; canonical tie favors selected reference then ID",
                           "semantics": "force exactly one chunk, then selected reference in projection; deployed controller replans next boundary. Scores are reference-relative counterfactuals, NOT predictions of full replanned policy completion",
                           "guard": "switch only for strictly lower predicted cost than reference by epsilon+1e-8; any rollout failure returns reference; no real-performance error guarantee and no uncertainty-scenario guard implemented",
                           "guidance_limit": "owner order is only an enumeration-order control; all actions evaluated and canonical ties imply identical behavior, not a new release-set benefit",
                           "boundary": "CPU/synthetic GPU-only homogeneous fixed placement. Same four near-batch development windows; no validation/test metrics, no predictor calibration, no NS-3/Accel-Sim timing. Double-continuation diagnostic work included in host costs."},
              "checks": {"simple_baselines_replay_step23": True, "guided_unguided_complete_events_identical": True},
              "code_sha256": {str(p): bench.sha(p) for p in (Path(__file__), Path("src/ai_cluster_agent/release_one_step.py"),
                  Path("src/ai_cluster_agent/release_fair.py"), Path("src/ai_cluster_agent/release_search.py"),
                  Path("src/ai_cluster_agent/release_diagnostics.py"), scripts/"benchmark-release-fair.py", scripts/"benchmark-release-search.py")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"split": "development", "summary": summary, "checks": output["checks"]}, indent=2))


if __name__ == "__main__":
    main()
