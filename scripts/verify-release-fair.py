#!/usr/bin/env python3
"""Check action-preserving optimization, matched search, causality and replay."""
import argparse
import json
from pathlib import Path


def deterministic(value):
    if isinstance(value, dict):
        return {k: deterministic(v) for k, v in value.items()
                if k not in {"host_decision_ns", "max_host_decision_ns"}}
    if isinstance(value, list):
        return [deterministic(v) for v in value]
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--optimized", type=Path, required=True)
    ap.add_argument("--repeat", type=Path, required=True)
    args = ap.parse_args()
    reference, optimized, repeat = [json.loads(p.read_text()) for p in
                                    (args.reference, args.optimized, args.repeat)]
    assert reference["split"] == optimized["split"] == repeat["split"] == "development"
    assert reference["input_sha256"] == optimized["input_sha256"]
    assert deterministic(optimized) == deterministic(repeat), "nondeterministic replay"
    decisions, matched, skipped, checked_runs = 0, 0, 0, 0
    same_candidate_sets, same_next_actions = 0, 0
    for before, after in zip(reference["windows"], optimized["windows"]):
        assert before["job_ids"] == after["job_ids"]
        for policy, result in after["runs"].items():
            old = before["runs"][policy]
            assert old["jobs"] == result["jobs"], "completion changed"
            assert old["events"] == result["events"], "actual event trace changed"
            arrivals = {j["id"]: j["arrival_us"] for j in result["jobs"]}
            for row in result["audit"]:
                decisions += 1
                assert all(arrivals[i] <= row["time_us"] for i in row["snapshot"]["jobs"])
                for state in row["snapshot"]["jobs"].values():
                    assert not {"end", "finish", "compute_us", "post_us"}.intersection(state)
                if row["pools"]:
                    a, b = row["pools"].values()
                    assert a["attempts"] == b["attempts"]
                    for pool in (a, b):
                        scores = pool["scores"]
                        assert len(scores) == len({tuple(s["order"]) for s in scores})
                        assert all(s["cost"] is not None for s in scores)
                    assert row["fallback"] is None
                    same_candidate_sets += ({tuple(s["order"]) for s in a["scores"]} ==
                                            {tuple(s["order"]) for s in b["scores"]})
                    ready = {i: s for i, s in row["snapshot"]["jobs"].items() if s["phase"] == "ready"}
                    base = min(ready, key=lambda i: (ready[i]["remaining_bytes"], i))
                    actions = []
                    for pool in (a, b):
                        scores = pool["scores"]
                        best = min(scores, key=lambda s: s["cost"])
                        order = best["order"] if scores[0]["cost"]-best["cost"] > 0 else []
                        actions.append(next((i for i in order if i in ready), base))
                    same_next_actions += actions[0] == actions[1]
                    matched += 1
                if row["skip_reason"]:
                    assert not row["pools"]
                    skipped += 1
            owners, placement, computed, inflight = {}, {}, set(), None
            for event in result["events"]:
                i, kind = event["job"], event["event"]
                if kind == "admit":
                    placement[i] = event["placement"]
                    for gpu in placement[i]:
                        assert gpu not in owners
                        owners[gpu] = i
                elif kind == "compute_done":
                    computed.add(i)
                elif kind == "send":
                    assert inflight is None and i in computed
                    assert all(owners[g] == i for g in placement[i])
                    inflight = (i, event["bytes"])
                elif kind == "receive":
                    assert inflight == (i, event["bytes"])
                    inflight = None
                elif kind == "release":
                    assert inflight is None or inflight[0] != i
                    for gpu in placement[i]:
                        assert owners.pop(gpu) == i
            assert not owners and inflight is None
            checked_runs += 1
    costs = {}
    for policy in ("search_all", "release_set"):
        a, b = reference["summary"][policy], optimized["summary"][policy]
        costs[policy] = {"reference_mean_rollouts": a["rollout_attempts"],
                         "optimized_mean_rollouts": b["rollout_attempts"],
                         "reference_mean_rollout_events": a["rollout_events"],
                         "optimized_mean_rollout_events": b["rollout_events"],
                         "reference_mean_host_decision_ms": a["host_decision_ns"]/1e6,
                         "optimized_mean_host_decision_ms": b["host_decision_ns"]/1e6}
    print(json.dumps({"checked_policy_windows": checked_runs, "decisions": decisions,
                      "matched_search_snapshots": matched, "skipped_search_decisions": skipped,
                      "matched_snapshots_identical_candidate_sets": same_candidate_sets,
                      "matched_snapshots_identical_next_action": same_next_actions,
                      "identical_actual_events_and_completions": True,
                      "repeat_equal_excluding_host_timings": True, "causal_lease_checks": True,
                      "development_jct_us": {p: s["mean_jct_us"] for p,s in optimized["summary"].items()},
                      "paired_window_jct_difference": optimized["paired_window_jct_difference"],
                      "descriptive_ci": optimized["paired_bootstrap_descriptive"],
                      "costs": costs}, indent=2))


if __name__ == "__main__":
    main()
