#!/usr/bin/env python3
"""Independent evidence checks and compact diagnosis for step 23."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k,v in value.items() if k not in {"host_decision_ns", "max_host_decision_ns"}}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("--reference", type=Path, default=Path("runs/release-fair-20261117/development-optimized-v2.json"))
    ap.add_argument("--repeat", type=Path)
    args = ap.parse_args()
    data = json.loads(args.result.read_text())
    reference = json.loads(args.reference.read_text())
    assert data["split"] == reference["split"] == "development"
    assert data["reference_sha256"] == sha(args.reference)
    assert data["input_sha256"] == reference["input_sha256"]
    if args.repeat:
        assert clean(data) == clean(json.loads(args.repeat.read_text())), "repeat mismatch"
    windows = data["windows"]
    assert len(windows) == 4
    total = Counter()
    details = []
    for index,w in enumerate(windows):
        assert w["job_ids"] == reference["windows"][index]["job_ids"]
        original = w["variants"]["original"]
        for mode,runs in w["variants"].items():
            for policy,result in runs.items():
                total["policy_windows"] += 1
                assert len(result["jobs"]) == 24
                assert [j["id"] for j in result["jobs"]] == w["job_ids"]
                assert all(j["arrival_us"] <= j["start_us"] <= j["finish_us"] for j in result["jobs"])
                actual_jct = sum(j["finish_us"]-j["arrival_us"] for j in result["jobs"])/24
                assert math.isclose(actual_jct, result["metrics"]["mean_jct_us"], abs_tol=1e-9)
                if mode == "original":
                    old = reference["windows"][index]["runs"][policy]
                    assert result["events"] == old["events"] and result["jobs"] == old["jobs"]
                elif policy in {"shortest", "gpu_release", "inherit"}:
                    assert result["events"] == original[policy]["events"]
                for r in result["audit"]:
                    if r["pools"]:
                        a,b = r["pools"].values()
                        assert a["attempts"] == b["attempts"]
                    assert r["fallback"] is None
                    for s in r["snapshot"]["jobs"].values():
                        assert s["arrival_us"] <= r["time_us"]
                        assert not {"compute_us", "post_us", "end", "finish"}.intersection(s)
        release = original["release_set"]
        # Independently recompute group counts directly from the saved snapshots.
        for r in release["audit"]:
            states = r["snapshot"]["jobs"]
            owners = {int(k):v for k,v in r["snapshot"]["owners"].items()}
            ready = {i for i,s in states.items() if s["phase"] == "ready"}
            total["release_decisions"] += 1
            total["single_ready"] += len(ready) == 1
            total["multiple_ready"] += len(ready) > 1
            groups = [{owners[g] for g in s["placement"] if g in owners}
                      for s in states.values() if s["phase"] == "queued"]
            total["multi_owner_snapshots"] += any(len(g) >= 2 for g in groups)
            total["multi_ready_owner_snapshots"] += any(len(g & ready) >= 2 for g in groups)
        for row in w["offline_diagnostics"]:
            total["offline_snapshots"] += 1
            actual = next(r for r in release["audit"] if r["time_us"] == row["time_us"])
            assert row["observed_ids"] == sorted(actual["snapshot"]["jobs"])
            send = next(e for e in release["events"] if e["event"] == "send" and e["time_us"] == row["time_us"])
            assert send["job"] == row["chosen_action"]
            assert max(j["arrival_us"] for j in release["jobs"]) <= row["time_us"]
            chosen_replay = next(s["offline_first_then_original_predicted_replan_cost"] for s in row["one_step"]
                                 if s["action"] == row["chosen_action"])
            actual_remaining = sum(j["finish_us"]-row["time_us"] for j in release["jobs"] if j["id"] in row["observed_ids"])
            assert math.isclose(chosen_replay, actual_remaining, abs_tol=1e-7)
            for pool in actual["pools"].values():
                for s in pool["scores"]:
                    offline = next(v for v in row["scores"] if v["order"] == s["order"])
                    assert math.isclose(offline["predicted_persistent_order_cost"], s["cost"], abs_tol=1e-8)
            scores = row["scores"]
            bounded = [s for s in scores if s["in_release_pool"]]
            pred = min(bounded, key=lambda s: s["predicted_persistent_order_cost"])
            truth = min(bounded, key=lambda s: s["offline_true_persistent_order_cost"])
            total["true_pool_changes_argmin_action"] += pred["next_action"] != truth["next_action"]
            total["strict_true_order_regret"] += pred["offline_true_persistent_order_cost"] > truth["offline_true_persistent_order_cost"]+1e-8
            total["single_action_replan_improvement"] += min(s["offline_first_then_original_predicted_replan_cost"] for s in row["one_step"]) < chosen_replay-1e-8
        divergence = w["first_divergence_from_inherit"]
        if divergence:
            at = divergence["event_index"]
            assert release["events"][:at] == original["inherit"]["events"][:at]
            assert release["events"][at] != original["inherit"]["events"][at]
            t = divergence["release_set_event"]["time_us"]
            row = next(d for d in w["offline_diagnostics"] if d["time_us"] == t)
            details.append({"window": index, "first_divergence": divergence,
                            "offline": row, "per_job_jct_minus_inherit": w["per_job_jct_minus_inherit"]})
    expected = data["opportunity_counts_release_trajectory_only"]
    assert total["release_decisions"] == expected["decisions"]
    assert total["single_ready"] == expected["single_ready"]
    assert total["multiple_ready"] == expected["multiple_ready"]
    assert total["multi_owner_snapshots"] == expected["has_multi_owner"]
    assert total["multi_ready_owner_snapshots"] == expected["has_multi_ready_owner"]
    print(json.dumps({"counts": dict(total), "checks_passed": True,
                      "repeat_equal_excluding_host_timings": bool(args.repeat),
                      "arrival_diagnostics": [w["arrival_diagnostic"] for w in windows],
                      "variant_summary": {m: {"release_mean_jct": v["mean_jct_us"]["release_set"],
                                              "search_all_mean_jct": v["mean_jct_us"]["search_all"],
                                              "release_minus_inherit": v["release_minus_inherit"],
                                              "descriptive_ci": v["descriptive_ci"],
                                              "release_trace_equal_original": v["release_trace_equal_to_original"]}
                                          for m,v in data["summary"].items()},
                      "first_divergence_details": details}, indent=2))


if __name__ == "__main__":
    main()
