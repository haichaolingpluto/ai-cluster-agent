#!/usr/bin/env python3
"""Step 23: frozen development sensitivity and OFFLINE causal diagnosis."""
import argparse
import importlib.util
import json
import statistics
from collections import Counter
from pathlib import Path

from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_diagnostics import (DiagnosticEngine, prediction_variant,
                                                 summarize_opportunities)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def offline_summary(rows):
    counts = Counter()
    for row in rows:
        scores = row["scores"]
        pool = [s for s in scores if s["in_release_pool"]]
        pred = min(pool, key=lambda s: s["predicted_persistent_order_cost"])
        true = min(pool, key=lambda s: s["offline_true_persistent_order_cost"])
        expanded = min(scores, key=lambda s: s["offline_true_persistent_order_cost"])
        chosen = next(s for s in row["one_step"] if s["action"] == row["chosen_action"])
        onebest = min(row["one_step"], key=lambda s: s["offline_true_first_then_shortest_cost"])
        counts["snapshots"] += 1
        counts["different_from_inherit_action"] += row["chosen_action"] != row["inherit_action_same_state"]
        counts["true_pool_argmin_changes_predicted_next_action"] += pred["next_action"] != true["next_action"]
        counts["predicted_best_order_has_strict_true_regret"] += (pred["offline_true_persistent_order_cost"] >
                                                                  true["offline_true_persistent_order_cost"]+1e-8)
        true_actions = {s["next_action"] for s in pool if s["offline_true_persistent_order_cost"] <=
                        true["offline_true_persistent_order_cost"]+1e-8}
        counts["predicted_best_action_outside_true_pool_optimal_actions"] += pred["next_action"] not in true_actions
        counts["expanded_true_order_strictly_better_than_pool"] += (expanded["offline_true_persistent_order_cost"] <
                                                                    true["offline_true_persistent_order_cost"]-1e-8)
        counts["true_one_step_shortest_strictly_better_than_chosen"] += (onebest["offline_true_first_then_shortest_cost"] <
                                                                       chosen["offline_true_first_then_shortest_cost"]-1e-8)
        counts["dynamic_inherit_predicted_better_than_best_pool"] += (row["predicted_dynamic_inherit_cost"] <
                                                                    pred["predicted_persistent_order_cost"]-1e-8)
        counts["one_step_replan_strictly_better_than_chosen"] += (min(s["offline_first_then_original_predicted_replan_cost"] for s in row["one_step"]) <
                                                                  chosen["offline_first_then_original_predicted_replan_cost"]-1e-8)
    return dict(counts)


def first_divergence(a, b):
    for index, (x, y) in enumerate(zip(a["events"], b["events"])):
        if x != y:
            return {"event_index": index, "release_set_event": x, "inherit_event": y,
                    "identical_event_prefix": True}
    if a["events"] != b["events"]:
        raise ValueError("unexpected prefix-only divergence")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("runs/release-input-audit-20261117/frozen"))
    ap.add_argument("--reference", type=Path, default=Path("runs/release-fair-20261117/development-optimized-v2.json"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite evidence")
    scripts = Path(__file__).parent
    bench = module("fair_benchmark", scripts/"benchmark-release-fair.py")
    legacy = module("profile", scripts/"benchmark-release-search.py")
    rows, manifest = bench.load_development(args.inputs)
    reference = json.loads(args.reference.read_text())
    if reference["split"] != "development" or reference["input_sha256"] != bench.sha(args.inputs/"development.json"):
        raise ValueError("reference split or input mismatch")
    for path in (Path("src/ai_cluster_agent/release_fair.py"), Path("src/ai_cluster_agent/release_search.py")):
        if bench.sha(path) != reference["code_sha256"][str(path)]:
            raise ValueError("reference engine changed: " + str(path))
    if bench.sha(scripts/"benchmark-release-search.py") != manifest["generator_hashes"]["scripts/benchmark-release-search.py"]:
        raise ValueError("frozen synthetic profile changed")
    variants = ("original", "half_error", "double_error", "constant_compute", "constant_post", "constant_both")
    policies = ("shortest", "gpu_release", "inherit", "search_all", "release_set")
    windows = []
    for start in range(0, 96, 24):
        block = rows[start:start+24]
        jobs = [legacy.synthetic_job((float(r["arrival_raw"]), r["job_id"], r["total_gpus"]),
                                     float(block[0]["arrival_raw"]), 8) for r in block]
        window = {"window": start//24, "job_ids": [j.id for j in jobs], "variants": {}}
        for variant in variants:
            runs = {}
            for policy in policies:
                cls = DiagnosticEngine if variant == "original" and policy == "release_set" else FairEngine
                engine = cls(prediction_variant(jobs, variant), capacity=8, bandwidth=4096,
                             chunk_bytes=16384, latency=.5, max_wait=250, policy=policy,
                             k=6, l=2, epsilon=0, event_budget=200000,
                             rollout_budget=13, rollout_event_budget=200000, record=True)
                result = engine.run()
                if variant == "original":
                    old = reference["windows"][start//24]["runs"][policy]
                    if result["events"] != old["events"] or result["jobs"] != old["jobs"]:
                        raise AssertionError("step22 replay or offline noninterference failed")
                if isinstance(engine, DiagnosticEngine):
                    window["opportunity"] = summarize_opportunities(result)
                    window["offline_diagnostics"] = engine.offline_diagnostics
                    window["offline_summary"] = offline_summary(engine.offline_diagnostics)
                    window["arrival_diagnostic"] = {
                        "last_arrival_us": max(j.arrival_us for j in jobs),
                        "first_send_us": next(e["time_us"] for e in result["events"] if e["event"] == "send"),
                        "first_multi_ready_decision_us": min((r["time_us"] for r in engine.offline_diagnostics), default=None),
                        "all_arrived_before_every_multi_ready_decision": all(max(j.arrival_us for j in jobs) <= r["time_us"] for r in engine.offline_diagnostics)}
                    for d in engine.offline_diagnostics:
                        # Verify offline continuation at chosen action against actual
                        # completion when no unobserved future arrivals remain.
                        if max(j.arrival_us for j in jobs) <= d["time_us"]:
                            actual = sum(j["finish_us"]-d["time_us"] for j in result["jobs"] if j["id"] in d["observed_ids"])
                            replay = next(s["offline_first_then_original_predicted_replan_cost"] for s in d["one_step"] if s["action"] == d["chosen_action"])
                            if abs(actual-replay) > 1e-7:
                                raise AssertionError("offline chosen-action replay does not match real continuation")
                runs[policy] = result
            window["variants"][variant] = runs
            if variant != "original":
                for policy in ("shortest", "gpu_release", "inherit"):
                    if runs[policy]["events"] != window["variants"]["original"][policy]["events"]:
                        raise AssertionError("prediction-insensitive baseline changed")
        original = window["variants"]["original"]
        window["first_divergence_from_inherit"] = first_divergence(original["release_set"], original["inherit"])
        peer = {j["id"]: j for j in original["inherit"]["jobs"]}
        window["per_job_jct_minus_inherit"] = [{"id": j["id"], "difference_us": j["jct_us"]-peer[j["id"]]["jct_us"]}
                                               for j in original["release_set"]["jobs"]]
        windows.append(window)
    summary = {}
    for variant in variants:
        jct = {p: [w["variants"][variant][p]["metrics"]["mean_jct_us"] for w in windows] for p in policies}
        diff = [a-b for a,b in zip(jct["release_set"], jct["inherit"])]
        summary[variant] = {"window_jct_us": jct,
                            "mean_jct_us": {p: statistics.mean(v) for p,v in jct.items()},
                            "mean_decision_costs": {p: {key: statistics.mean(w["variants"][variant][p]["metrics"][key] for w in windows)
                                                        for key in ("decisions", "rollout_attempts", "rollout_events", "fallback_decisions", "host_decision_ns")}
                                                    for p in policies},
                            "release_minus_inherit": diff, "descriptive_ci": legacy.bootstrap_ci(diff),
                            "release_trace_equal_to_original": [w["variants"][variant]["release_set"]["events"] ==
                                                                   w["variants"]["original"]["release_set"]["events"] for w in windows]}
    counts = Counter()
    offline = Counter()
    for w in windows:
        counts.update(w["opportunity"]["counts"])
        offline.update(w["offline_summary"])
    output = {"schema_version": 1, "split": "development", "input_sha256": bench.sha(args.inputs/"development.json"),
              "reference_sha256": bench.sha(args.reference),
              "protocol": {"k": 6, "l": 2, "rollout_budget": 13, "epsilon": 0,
                           "prediction_variants": list(variants),
                           "sensitivity": "half/double scale joint synthetic relative error with fixed sign and ranks; constant_compute/post change one field, constant_both is joint reference, not a single-field ablation",
                           "offline": "only arrived unfinished jobs; true durations used after policy selects, never control live action; enumerate persistent active-owner orders of length <=3 (max4 owners), not an optimal scheduler; first-action continuations separately use shortest, inherit, or original predicted release_set replanning; cloned true ledger never changes predictions",
                           "budget_limit": "matching B depends on release candidate count; unguided search is NOT budget-independent of waiting groups",
                           "statistics": "four development windows; descriptive paired bootstrap only; no validation/test metrics",
                           "boundary": "CPU/synthetic only; host ns measures policy bookkeeping, excludes offline diagnostics; no actual GPU/NS-3/Accel-Sim timing"},
              "summary": summary, "opportunity_counts_release_trajectory_only": dict(counts),
              "offline_summary": dict(offline), "windows": windows,
              "checks": {"step22_exact_events_and_completions_replayed": True,
                         "offline_diagnosis_noninterference": True, "prediction_insensitive_baselines_invariant": True},
              "code_sha256": {str(p): bench.sha(p) for p in (Path(__file__),
                   Path("src/ai_cluster_agent/release_diagnostics.py"),
                   Path("src/ai_cluster_agent/release_fair.py"), Path("src/ai_cluster_agent/release_search.py"),
                   scripts/"benchmark-release-fair.py", scripts/"benchmark-release-search.py")}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k: output[k] for k in ("summary", "opportunity_counts_release_trajectory_only", "offline_summary", "checks")}, indent=2))


if __name__ == "__main__":
    main()
