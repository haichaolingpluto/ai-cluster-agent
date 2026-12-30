#!/usr/bin/env python3
"""Evaluate fixed-placement release-set counterfactual search on Alibaba job/task structure.

Only job start times and task GPU requests come from the public tables. Compute,
post-compute, payload, and prediction values are deterministic synthetic fields;
job end times are never used as durations.
"""
import argparse
import csv
import hashlib
import json
import random
import statistics
from pathlib import Path
from ai_cluster_agent.release_search import Engine, Job

JOB_COLUMNS = ["job_name", "inst_id", "user", "status", "start_time", "end_time"]
TASK_COLUMNS = ["job_name", "task_name", "inst_num", "status", "start_time",
                "end_time", "plan_cpu", "plan_mem", "plan_gpu", "gpu_type"]


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_structure(root, capacity, limit, min_gpus):
    jobs = {}
    audit = {"job_rows": 0, "job_rows_valid": 0, "task_rows": 0,
             "task_rows_malformed": 0, "task_rows_invalid": 0,
             "task_rows_orphan": 0, "eligible_jobs": 0,
             "rejected_no_valid_task": 0, "rejected_nonintegral_or_oversize": 0}
    with (root / "pai_job_table.csv").open(newline="", errors="replace") as f:
        for row in csv.reader(f):
            audit["job_rows"] += 1
            if len(row) != len(JOB_COLUMNS):
                continue
            try:
                arrival = int(float(row[4]))
            except (TypeError, ValueError):
                continue
            jobs[row[0]] = {"arrival_raw": arrival, "tasks": []}
            audit["job_rows_valid"] += 1
    with (root / "pai_task_table.csv").open(newline="", errors="replace") as f:
        for row in csv.reader(f):
            audit["task_rows"] += 1
            if len(row) != len(TASK_COLUMNS):
                audit["task_rows_malformed"] += 1
                continue
            if row[0] not in jobs:
                audit["task_rows_orphan"] += 1
                continue
            try:
                instances = int(float(row[2]))
                gpu_each = float(row[8]) / 100.0
                if instances < 1 or gpu_each <= 0 or gpu_each != int(gpu_each):
                    raise ValueError
            except (TypeError, ValueError):
                audit["task_rows_invalid"] += 1
                continue
            jobs[row[0]]["tasks"].append((instances, int(gpu_each)))
    eligible = []
    for job_id, value in jobs.items():
        if not value["tasks"]:
            audit["rejected_no_valid_task"] += 1
            continue
        total = sum(instances * gpu_each for instances, gpu_each in value["tasks"])
        if total < min_gpus or total > capacity or total != int(total):
            audit["rejected_nonintegral_or_oversize"] += 1
            continue
        eligible.append((value["arrival_raw"], job_id, int(total)))
    eligible.sort(key=lambda x: (x[0], x[1]))
    selected = eligible[:limit]
    audit["eligible_jobs"] = len(eligible)
    audit["selected_jobs"] = len(selected)
    return selected, audit


def synthetic_job(row, anchor, capacity):
    arrival_raw, job_id, gpu_count = row
    digest = hashlib.sha256(("release-search/" + job_id).encode()).digest()
    # Arrival order/gaps are from the table; scale only the time unit for this model.
    arrival_us = (arrival_raw - anchor) / 10000.0
    compute_us = 40.0 + int.from_bytes(digest[0:2], "big") % 121
    post_us = 4.0 + digest[2] % 25
    payload = 2048 + int.from_bytes(digest[3:5], "big") % 32769
    predicted_compute = compute_us * (0.82 + digest[5] / 255.0 * 0.36)
    predicted_post = post_us * (0.82 + digest[6] / 255.0 * 0.36)
    offset = digest[7] % capacity
    placement = tuple((offset + k) % capacity for k in range(gpu_count))
    return Job(job_id, arrival_us, placement, compute_us, post_us, payload,
               predicted_compute, predicted_post)


def make_windows(selected, size):
    windows = []
    for start in range(0, len(selected), size):
        rows = selected[start:start + size]
        if len(rows) < size:
            break
        anchor = rows[0][0]
        windows.append([synthetic_job(row, anchor, 8) for row in rows])
    return windows


def run_policy(jobs, policy, k=4, l=2, epsilon=0.0, record=False):
    return Engine(jobs, capacity=8, bandwidth=4096.0, chunk_bytes=16384,
                  latency=0.5, max_wait=250.0, policy=policy, k=k, l=l,
                  epsilon=epsilon, event_budget=200000, record=record).run()


def compact(result):
    rows = result["jobs"]
    metric = result["metrics"]
    return {"completed": metric["completed"],
            "mean_jct_us": metric["mean_jct_us"],
            "p95_jct_us": sorted(r["jct_us"] for r in rows)[max(0, int(len(rows) * .95) - 1)],
            "mean_waiting_us": metric["mean_waiting_us"],
            "p95_waiting_us": sorted(r["waiting_us"] for r in rows)[max(0, int(len(rows) * .95) - 1)],
            "max_waiting_us": metric["max_waiting_us"],
            "makespan_us": metric["makespan_us"],
            "candidate_evaluations": metric["candidate_evaluations"]}


def mean_metric(records, key):
    return statistics.mean(r[key] for r in records) if records else None


def bootstrap_ci(values, seed=20261105, samples=2000, unit="paired difference per window"):
    rng = random.Random(seed)
    if not values:
        return {"mean": None, "ci95": [None, None]}
    mean = statistics.mean(values)
    draws = []
    for _ in range(samples):
        draws.append(statistics.mean(rng.choice(values) for _ in values))
    draws.sort()
    return {"mean": mean, "ci95": [draws[int(.025 * samples)], draws[int(.975 * samples) - 1]],
            "samples": samples, "unit": unit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cluster-trace-gpu-v2020")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=192)
    ap.add_argument("--window-size", type=int, default=24)
    ap.add_argument("--min-gpus", type=int, default=2)
    args = ap.parse_args()
    root = Path(args.data)
    selected, audit = load_structure(root, capacity=8, limit=args.limit, min_gpus=args.min_gpus)
    if len(selected) < args.window_size * 4:
        raise SystemExit("not enough eligible rows for development/validation/holdout windows")
    windows = make_windows(selected, args.window_size)
    # Keep two development, two validation, and the rest as untouched holdout windows.
    dev = windows[:2]
    validation = windows[2:4]
    holdout = windows[4:]
    grid = [(k, l, eps) for k in (2, 4, 6) for l in (1, 2, 3) for eps in (0.0, 1.0)]
    tuning = []
    for k, l, eps in grid:
        records = [compact(run_policy(jobs, "release_set", k, l, eps)) for jobs in validation]
        tuning.append({"k": k, "l": l, "epsilon": eps,
                       "validation_mean_jct_us": mean_metric(records, "mean_jct_us"),
                       "validation_mean_waiting_us": mean_metric(records, "mean_waiting_us"),
                       "validation_records": records})
    selected_tuning = min(tuning, key=lambda x: (x["validation_mean_jct_us"],
                                                  x["validation_mean_waiting_us"],
                                                  x["k"], x["l"], x["epsilon"]))
    params = {key: selected_tuning[key] for key in ("k", "l", "epsilon")}
    policies = ["fifo", "shortest", "gpu_release", "inherit", "release_set"]
    holdout_records = {p: [] for p in policies}
    for jobs in holdout:
        for policy in policies:
            if policy == "release_set":
                result = run_policy(jobs, policy, **params)
            else:
                result = run_policy(jobs, policy)
            holdout_records[policy].append(compact(result))
    summary = {}
    for policy, records in holdout_records.items():
        summary[policy] = {key: mean_metric(records, key)
                           for key in ("mean_jct_us", "p95_jct_us", "mean_waiting_us",
                                       "p95_waiting_us", "max_waiting_us", "makespan_us",
                                       "candidate_evaluations")}
    paired = [a["mean_jct_us"] - b["mean_jct_us"]
              for a, b in zip(holdout_records["release_set"], holdout_records["shortest"])]
    paired_by_baseline = {
        policy: bootstrap_ci([a["mean_jct_us"] - b["mean_jct_us"]
                              for a, b in zip(holdout_records["release_set"],
                                               holdout_records[policy])],
                     unit=f"release_set_mean_jct - {policy}_mean_jct per window")
        for policy in policies if policy != "release_set"
    }
    representative = compact(run_policy(holdout[-1], "release_set", **params, record=True))
    manifest = root / "download-manifest.json"
    source_hashes = {}
    if manifest.exists():
        declared = json.loads(manifest.read_text()).get("tables", [])
        for item in declared:
            path = Path(item["csv"])
            if path.exists():
                source_hashes[item["table"]] = {
                    "path": str(path.resolve()),
                    "declared_sha256": item["csv_sha256"],
                    "actual_sha256": sha256_file(path),
                    "verified": item["csv_sha256"] == sha256_file(path)}
    output = {
        "schema_version": 1,
        "source": str(root.resolve()),
        "source_hashes": source_hashes,
        "data_audit": audit,
        "dataset_fields_used": ["job_name", "start_time", "inst_num", "plan_gpu"],
        "selection": {"min_gpus": args.min_gpus, "max_gpus": 8},
        "dataset_fields_not_used_as_duration": ["job.end_time", "task.start_time", "task.end_time"],
        "synthetic_fields": ["compute_us", "post_us", "input_bytes_per_rank",
                             "predicted_compute_us", "predicted_post_us", "virtual placement"],
        "model": {"gpu_capacity": 8, "bandwidth_bytes_per_us": 4096.0,
                  "chunk_bytes": 16384, "latency_us": 0.5,
                  "fixed_placement": True, "admission": "FCFS-feasible",
                  "link": "one serialized aggregate ring-payload chunk",
                  "no_preemption": True, "no_future_arrival_in_policy_snapshot": True},
        "windows": {"total": len(windows), "development": len(dev),
                    "validation": len(validation), "holdout": len(holdout),
                    "window_size": args.window_size},
        "tuning_grid": [{"k": k, "l": l, "epsilon": eps} for k, l, eps in grid],
        "selected_parameters": params,
        "validation_selected_record": selected_tuning,
        "holdout_summary": summary,
        "paired_holdout_gain": bootstrap_ci(paired, unit="release_set_mean_jct - shortest_mean_jct per window"),
        "paired_holdout_gain_by_baseline": paired_by_baseline,
        "representative_release_set": representative,
        "boundary": "synthetic scheduling model driven by public job/task resource and arrival structure; not real GPU, NCCL, TCP, NS-3, or Accel-Sim timing"
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
