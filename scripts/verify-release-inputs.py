#!/usr/bin/env python3
"""Independently check frozen input identities, time splits, hashes and requests."""
import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--repeat", type=Path)
    args = ap.parse_args()
    report = json.loads((args.directory / "audit.json").read_text())
    historical = {r[1] for rows in report["legacy_selection"].values() for r in rows}
    seen, last = set(), Decimal(report["fresh_cutoff_exclusive_legacy_integer_second"]) + 1
    common = {}
    for name in ("development", "validation", "test"):
        path = args.directory / (name + ".json")
        assert digest(path) == report["splits"][name]["sha256"], "input hash mismatch"
        jobs = json.loads(path.read_text())
        assert len(jobs) == 96
        assert Decimal(jobs[0]["arrival_raw"]) >= last
        if name != "development":
            assert Decimal(jobs[0]["arrival_raw"]) > last, "time split overlap"
        ordered = sorted(jobs, key=lambda j: (Decimal(j["arrival_raw"]), j["job_id"]))
        assert jobs == ordered
        assert [j["job_id"] for j in jobs] == sum(report["splits"][name]["windows"], [])
        for job in jobs:
            assert set(job) == {"job_id", "arrival_raw", "roles", "total_gpus"}
            assert job["job_id"] not in seen | historical
            seen.add(job["job_id"])
            total, names = Decimal(0), set()
            for role in job["roles"]:
                assert set(role) == {"task_name", "source_line", "inst_num_raw", "plan_gpu_raw", "plan_cpu_raw", "plan_mem_raw", "gpu_type_raw"}
                assert role["task_name"] not in names
                names.add(role["task_name"])
                n, gpu = Decimal(role["inst_num_raw"]), Decimal(role["plan_gpu_raw"]) / 100
                assert n > 0 and gpu > 0 and n == int(n) and gpu == int(gpu)
                total += n * gpu
            assert total == job["total_gpus"] and 2 <= total <= 8
        last = Decimal(jobs[-1]["arrival_raw"])
        common[name] = sum(j["total_gpus"] <= 4 for j in jobs)
    if args.repeat:
        for filename in ("audit.json", "development.json", "validation.json", "test.json"):
            assert (args.directory / filename).read_bytes() == (args.repeat / filename).read_bytes(), filename
    print(json.dumps({"verified_jobs": len(seen), "disjoint_historical_ids": True,
                      "strictly_separated_time_splits": True,
                      "common_4_and_8_gpu_jobs_per_split": common,
                      "repeat_byte_identical": bool(args.repeat)}, indent=2))


if __name__ == "__main__":
    main()
