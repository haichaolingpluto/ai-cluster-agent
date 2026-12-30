#!/usr/bin/env python3
"""Audit legacy projections and freeze fresh inputs; never evaluates policies."""
import argparse
import importlib.util
import json
from decimal import Decimal
from pathlib import Path

from ai_cluster_agent.release_inputs import load_complete_jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cluster-trace-gpu-v2020")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.output)
    if out.exists():
        raise SystemExit("refusing to overwrite evidence directory")
    spec = importlib.util.spec_from_file_location(
        "legacy_release", Path(__file__).with_name("benchmark-release-search.py"))
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    manifest = json.loads((root / "download-manifest.json").read_text())
    hashes = {}
    for table in ("job", "task"):
        item = next(t for t in manifest["tables"] if t["table"] == table)
        path = root / ("pai_" + table + "_table.csv")
        actual = legacy.sha256_file(path)
        if actual != item["csv_sha256"]:
            raise SystemExit("source hash mismatch: " + table)
        hashes[table] = {"path": str(path.resolve()), "sha256": actual}
    old8, audit8 = legacy.load_structure(root, 8, 256, 2)
    old4, audit4 = legacy.load_structure(root, 4, 256, 2)
    strict, audit = load_complete_jobs(root)
    by_id = {j["job_id"]: j for j in strict}
    cutoff = max(r[0] for r in old8 + old4)
    # Legacy arrival was truncated to integer: exclude the entire last second.
    pool = [j for j in strict if Decimal(j["arrival_raw"]) >= cutoff + 1]
    splits, skipped = {}, []
    cursor = 0
    for name in ("development", "validation", "test"):
        block = pool[cursor:cursor + 96]
        if len(block) != 96:
            raise SystemExit("insufficient fresh jobs")
        splits[name] = block
        cursor += 96
        while cursor < len(pool) and Decimal(pool[cursor]["arrival_raw"]) == Decimal(block[-1]["arrival_raw"]):
            skipped.append(pool[cursor]["job_id"])
            cursor += 1
    historical_ids = {r[1] for r in old8 + old4}
    selected_ids = [j["job_id"] for block in splits.values() for j in block]
    assert len(set(selected_ids)) == 288
    assert not historical_ids.intersection(selected_ids)
    def compare(rows):
        rejected = [r[1] for r in rows if r[1] not in by_id]
        changed = [r[1] for r in rows if r[1] in by_id and r[2] != by_id[r[1]]["total_gpus"]]
        return {"count": len(rows), "rejected_by_strict": len(rejected),
                "rejected_ids": rejected, "changed_gpu_total_ids": changed}
    report = {
        "schema_version": 1, "source_hashes": hashes, "strict_audit": audit,
        "legacy_capacity8_audit": audit8, "legacy_capacity4_audit": audit4,
        "legacy_step19_192": compare(old8[:192]),
        "legacy_step20_capacity8_256": compare(old8),
        "legacy_step20_capacity4_256": compare(old4),
        "step19_step20_24_job_overlap": 192,
        "legacy_selection": {"capacity8": old8, "capacity4": old4},
        "fresh_cutoff_exclusive_legacy_integer_second": cutoff,
        "fresh_rule": "exact arrival >= cutoff + 1; 96 jobs per split; skip ties at split boundaries",
        "boundary_tie_skipped_ids": skipped,
        "splits": {name: {"count": len(block), "first_arrival": block[0]["arrival_raw"],
                          "last_arrival": block[-1]["arrival_raw"],
                          "windows": [[j["job_id"] for j in block[k:k+24]] for k in range(0,96,24)]}
                   for name, block in splits.items()},
        "protocol": {
            "selection": "all listed roles required; positive integral instances and GPUs per instance; CPU/fractional/invalid roles reject whole job; total GPU 2..8",
            "source_limits": "only supplied job/task rows; cannot prove absent roles or production gang/collective semantics",
            "projection": "GPU-only virtual homogeneous resource model; raw CPU/memory/type retained for audit but not enforced; no real GPU template binding",
            "capacity_comparison": "use same frozen jobs with total_gpus <= 4 for both capacities; publish excluded IDs; do not refill separately",
            "synthetic_profile": "legacy synthetic_job v1 retained: true durations plus deterministic +/-18% perturbation predictions, not independently trained",
            "baselines": ["fifo", "shortest", "gpu_release", "inherit", "search_all", "release_set"],
            "fairness_pending": "inherit already owner-aware; search_all shares maximum candidate count only; match actual rollout budgets and aging policy before comparison",
            "test_policy": "input inspection only in this step; freeze validation-selected parameters before any test metric run; later tuning after test use requires new test cohort",
            "independence": "disjoint jobs and nonoverlapping time ranges, not proof of statistical independence; only four test windows",
            "model": {"capacity": 8, "window_size": 24, "bandwidth": 4096, "chunk_bytes": 16384, "latency_us": 0.5, "max_wait_us": 250},
            "no_performance_claim": True}}
    out.mkdir(parents=True)
    for name, block in splits.items():
        path = out / (name + ".json")
        path.write_text(json.dumps(block, ensure_ascii=False, indent=2) + "\n")
        report["splits"][name]["sha256"] = legacy.sha256_file(path)
    report["generator_hashes"] = {str(p): legacy.sha256_file(p) for p in (
        Path(__file__), Path("src/ai_cluster_agent/release_inputs.py"),
        Path("scripts/benchmark-release-search.py"), Path("src/ai_cluster_agent/release_search.py"))}
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in {"legacy_selection", "protocol"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
