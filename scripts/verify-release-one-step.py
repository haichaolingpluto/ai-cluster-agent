#!/usr/bin/env python3
"""Independent trace, action-domain, selection and repetition evidence checks."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path


def deterministic(value):
    if isinstance(value, dict):
        return {k: deterministic(v) for k,v in value.items() if k not in {"host_decision_ns", "max_host_decision_ns"}}
    if isinstance(value, list):
        return [deterministic(v) for v in value]
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result", type=Path)
    ap.add_argument("--repeat", type=Path)
    ap.add_argument("--before-json-fix", type=Path)
    args = ap.parse_args()
    data = json.loads(args.result.read_text())
    assert data["split"] == "development" and len(data["windows"]) == 4
    if args.repeat:
        assert deterministic(data) == deterministic(json.loads(args.repeat.read_text())), "repeat differs"
    before = json.loads(args.before_json_fix.read_text()) if args.before_json_fix else None
    counts = Counter()
    per_mode = {}
    original_inherit_switches = []
    for w in data["windows"]:
        assert len(w["job_ids"]) == len(set(w["job_ids"])) == 24
        for mode,runs in w["variants"].items():
            for name,result in runs.items():
                counts["policy_windows"] += 1
                assert [j["id"] for j in result["jobs"]] == w["job_ids"]
                mean = sum(j["finish_us"]-j["arrival_us"] for j in result["jobs"])/24
                assert math.isclose(mean, result["metrics"]["mean_jct_us"], abs_tol=1e-8)
                if before:
                    old = before["windows"][w["window"]]["variants"][mode][name]
                    assert result["events"] == old["events"] and result["jobs"] == old["jobs"]
                owners, placements, computed, sending = {}, {}, set(), None
                sends = []
                for event in result["events"]:
                    kind, i = event["event"], event["job"]
                    if kind == "admit":
                        placements[i] = event["placement"]
                        for gpu in placements[i]:
                            assert gpu not in owners
                            owners[gpu] = i
                    elif kind == "compute_done":
                        computed.add(i)
                    elif kind == "send":
                        assert sending is None and i in computed
                        assert all(owners[g] == i for g in placements[i])
                        sending = (i, event["bytes"])
                        sends.append(event)
                    elif kind == "receive":
                        assert sending == (i,event["bytes"])
                        sending = None
                    elif kind == "release":
                        assert sending is None or sending[0] != i
                        for gpu in placements[i]:
                            assert owners.pop(gpu) == i
                assert not owners and sending is None
                if not name.startswith("one_step_"):
                    if mode != "original":
                        assert result["events"] == w["variants"]["original"][name]["events"]
                    continue
                continuation = name.split("_")[2]
                assert len(sends) == len(result["audit"])
                for r,send in zip(result["audit"], sends):
                    counts["one_step_decisions"] += 1
                    assert (r["time_us"],r["chosen"]) == (send["time_us"],send["job"])
                    if mode == "original" and name == "one_step_inherit_unguided" and r["chosen"] != r["reference_actions"]["inherit"]:
                        base_events = runs["inherit"]["events"]
                        mismatch = next((i for i,(a,b) in enumerate(zip(result["events"],base_events)) if a != b), None)
                        original_inherit_switches.append({"window": w["window"], "time_us": r["time_us"],
                            "reference_action": r["reference_actions"]["inherit"], "chosen": r["chosen"],
                            "predicted_gain_sum_remaining_us": r["predicted_gain"], "scores": r["scores"],
                            "first_event_divergence": mismatch,
                            "window_mean_jct_minus_inherit_us": result["metrics"]["mean_jct_us"]-runs["inherit"]["metrics"]["mean_jct_us"]})
                    actions = r["candidate_actions"]
                    assert len(actions) == len(set(actions))
                    assert set(r["reference_actions"].values()) <= set(actions)
                    assert r["fallback"] is None
                    if not r["scores"]:
                        assert r["rollout_attempts"] == 0
                        assert r["chosen"] == r["reference_actions"][continuation]
                        continue
                    counts["scored_decisions"] += 1
                    states = r["snapshot"]["jobs"]
                    ready = {i for i,s in states.items() if s["phase"] == "ready"}
                    assert set(actions) == ready and len(ready) <= 4
                    for s in states.values():
                        assert s["arrival_us"] <= r["time_us"]
                        assert not {"compute_us", "post_us", "end", "finish"}.intersection(s)
                    assert r["rollout_attempts"] == 2*len(ready)
                    choices = {}
                    for ref,scores in r["scores"].items():
                        assert {s["action"] for s in scores} == ready and len(scores) == len(ready)
                        costs = {s["action"]:s["predicted_cost"] for s in scores}
                        assert all(v is not None and math.isfinite(v) for v in costs.values())
                        base = r["reference_actions"][ref]
                        best = min(costs, key=lambda i: (costs[i], i != base, i))
                        gain = costs[base]-costs[best]
                        choices[ref] = best if gain > data["protocol"]["epsilon"]+1e-8 else base
                        if ref == continuation:
                            assert r["chosen"] == choices[ref]
                            assert math.isclose(r["predicted_gain"], gain if choices[ref] != base else 0., abs_tol=1e-8)
                    if r["guidance"] == "unguided" and mode == "original":
                        counts["original_unguided_scored_states"] += 1
                        counts["original_same_state_reference_choice_disagreement"] += choices["shortest"] != choices["inherit"]
            for ref in ("shortest", "inherit"):
                a,b = [runs["one_step_"+ref+"_"+g] for g in ("unguided", "owner_order")]
                assert a["events"] == b["events"] and a["jobs"] == b["jobs"]
                assert a["metrics"]["rollout_attempts"] == b["metrics"]["rollout_attempts"]
                assert a["metrics"]["rollout_events"] == b["metrics"]["rollout_events"]
                for x,y in zip(a["audit"], b["audit"]):
                    for r in x["scores"]:
                        assert sorted(x["scores"][r], key=lambda s:s["action"]) == sorted(y["scores"][r], key=lambda s:s["action"])
    for mode,s in data["summary"].items():
        per_mode[mode] = {}
        for name in ("one_step_shortest_unguided", "one_step_inherit_unguided"):
            metrics = s["mean_metrics"][name]
            differences = [w["variants"][mode][name]["metrics"]["mean_jct_us"]-
                           w["variants"][mode]["inherit"]["metrics"]["mean_jct_us"] for w in data["windows"]]
            assert differences == s["paired_window_jct_minus_inherit"][name]
            assert math.isclose(sum(differences)/4, s["descriptive_ci"][name]["mean"], abs_tol=1e-8)
            per_mode[mode][name] = {"mean_jct_us": metrics["mean_jct_us"], "switches_per_window": metrics["switches"],
                "rollouts_per_window": metrics["rollout_attempts"], "rollout_events_per_window": metrics["rollout_events"],
                "host_decision_ms_per_window": metrics["host_decision_ns"]/1e6,
                "paired_jct_minus_inherit": differences, "descriptive_ci": s["descriptive_ci"][name]}
    print(json.dumps({"checks_passed": True, "counts": dict(counts), "summary": per_mode,
                      "original_inherit_switches": original_inherit_switches,
                      "repeat_equal_excluding_host_timings": bool(args.repeat),
                      "events_unchanged_after_json_fix": bool(args.before_json_fix),
                      "scope": "development; paired continuations and canonical ties checked; no real performance guarantee"}, indent=2))


if __name__ == "__main__":
    main()
