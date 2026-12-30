#!/usr/bin/env python3
"""Run development ONLY from frozen step-21 inputs; no validation/test loading."""
import argparse
import hashlib
import importlib.util
import json
import statistics
from pathlib import Path

from ai_cluster_agent.release_fair import FairEngine


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_development(root):
    audit = json.loads((root / "audit.json").read_text())
    path = root / "development.json"
    if sha(path) != audit["splits"]["development"]["sha256"]:
        raise ValueError("development input hash mismatch")
    rows = json.loads(path.read_text())
    ids = [j["job_id"] for j in rows]
    if ids != sum(audit["splits"]["development"]["windows"], []) or len(set(ids)) != 96:
        raise ValueError("development window identity mismatch")
    return rows, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("runs/release-input-audit-20261117/frozen"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--disable-forced-skip", action="store_true")
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("refusing to overwrite output")
    rows, manifest = load_development(args.inputs)
    profile = Path(__file__).with_name("benchmark-release-search.py")
    if sha(profile) != manifest["generator_hashes"]["scripts/benchmark-release-search.py"]:
        raise ValueError("legacy synthetic profile changed since freeze")
    spec = importlib.util.spec_from_file_location("legacy_profile", profile)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    policies = ("fifo", "shortest", "gpu_release", "inherit", "search_all", "release_set")
    records = []
    for offset in range(0, 96, 24):
        block = rows[offset:offset+24]
        jobs = [legacy.synthetic_job((float(r["arrival_raw"]), r["job_id"], r["total_gpus"]),
                                     float(block[0]["arrival_raw"]), 8) for r in block]
        runs = {}
        for policy in policies:
            runs[policy] = FairEngine(jobs, capacity=8, bandwidth=4096, chunk_bytes=16384,
                                     latency=.5, max_wait=250, policy=policy, k=6, l=2,
                                     epsilon=0, event_budget=200000, rollout_budget=13,
                                     rollout_event_budget=200000,
                                     skip_forced=not args.disable_forced_skip, record=True).run()
            for decision in runs[policy]["audit"]:
                if decision["pools"]:
                    a, b = decision["pools"].values()
                    if a["attempts"] != b["attempts"]:
                        raise RuntimeError("unmatched actual rollout attempts")
        records.append({"window": offset//24, "job_ids": [j.id for j in jobs], "runs": runs})
    summary = {p: {k: statistics.mean(w["runs"][p]["metrics"][k] for w in records)
                   for k in records[0]["runs"][p]["metrics"]} for p in policies}
    differences = {p: [w["runs"]["release_set"]["metrics"]["mean_jct_us"] -
                       w["runs"][p]["metrics"]["mean_jct_us"] for w in records]
                   for p in policies if p != "release_set"}
    output = {"schema_version": 1, "split": "development", "input_sha256": sha(args.inputs/"development.json"),
              "parameters": {"k": 6, "l": 2, "epsilon": 0, "max_wait": 250,
                             "rollout_budget": 13, "rollout_event_budget": 200000},
              "protocol": "Both pools evaluated on every search snapshot; B=min(13, distinct release orders, distinct unguided orders), including baseline. No padding. Shared per-rollout event upper bound; actual event work and host cost reported, not equalized. Failed rollout causes baseline fallback. All policies use identical oldest-overdue-block override.",
              "search_all_adaptation": "unguided permutations of active communication-bearing jobs (ready or computing), same order language as release_set; differs from legacy ready-only search_all",
              "boundary": "GPU-only homogeneous synthetic timing/placement; CPU/memory/type retained in source but not enforced; predictions are synthetic truth perturbations. Diagnostic double evaluation cost is not deployment cost. Development results only; no generalization or hardware claims.",
              "summary": summary, "paired_window_jct_difference": differences,
              "paired_bootstrap_descriptive": {p: legacy.bootstrap_ci(v) for p,v in differences.items()},
              "windows": records,
              "code_sha256": {str(p): sha(p) for p in (Path(__file__), profile,
                  Path("src/ai_cluster_agent/release_fair.py"), Path("src/ai_cluster_agent/release_search.py"))}}
    output["parameters"]["skip_forced"] = not args.disable_forced_skip
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"split": output["split"], "summary": summary,
                      "paired_window_jct_difference": differences}, indent=2))


if __name__ == "__main__":
    main()
