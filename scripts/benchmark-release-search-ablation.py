#!/usr/bin/env python3
"""Ablation and size/capacity checks for release-set search.

The same public job/task structure and synthetic profiles as step 19 are used.
No end time is converted into a duration.
"""
import argparse
import importlib.util
import json
import statistics
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("release_benchmark", HERE / "benchmark-release-search.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def make_windows(rows, size, capacity, count=8):
    result = []
    for start in range(0, len(rows), size):
        block = rows[start:start + size]
        if len(block) < size or len(result) >= count:
            break
        result.append([mod.synthetic_job(row, block[0][0], capacity) for row in block])
    return result


def run(jobs, policy, capacity=None, k=6, l=2, max_wait=250.0, no_prediction=False):
    if no_prediction:
        jobs = [replace(j, predicted_compute_us=100.0, predicted_post_us=16.0) for j in jobs]
    if capacity is None:
        capacity = max(max(j.placement) + 1 for j in jobs)
    return mod.Engine(jobs, capacity=capacity,
                      bandwidth=4096.0, chunk_bytes=16384, latency=0.5,
                      max_wait=max_wait, policy=policy, k=k, l=l,
                      epsilon=0.0, event_budget=200000, record=False).run()


def compact(result):
    return mod.compact(result)


def mean(records, key):
    return statistics.mean(x[key] for x in records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cluster-trace-gpu-v2020")
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=256)
    ap.add_argument("--min-gpus", type=int, default=2)
    ap.add_argument("--windows", type=int, default=8)
    args = ap.parse_args()
    root = Path(args.data)

    base_rows, audit = mod.load_structure(root, capacity=8, limit=args.limit,
                                          min_gpus=args.min_gpus)
    base_windows = make_windows(base_rows, 24, 8, args.windows)
    variants = {
        "shortest_no_release_set": lambda jobs: run(jobs, "shortest", capacity=8),
        "release_set": lambda jobs: run(jobs, "release_set", capacity=8),
        "release_set_no_prediction": lambda jobs: run(jobs, "release_set", capacity=8, no_prediction=True),
        "release_set_no_aging": lambda jobs: run(jobs, "release_set", capacity=8, max_wait=1.0e12),
        "release_set_shallow": lambda jobs: run(jobs, "release_set", capacity=8, k=2, l=1),
    }
    ablation = {}
    for name, fn in variants.items():
        records = [compact(fn(jobs)) for jobs in base_windows]
        ablation[name] = {
            "windows": records,
            "mean_jct_us": mean(records, "mean_jct_us"),
            "mean_waiting_us": mean(records, "mean_waiting_us"),
            "mean_makespan_us": mean(records, "makespan_us"),
        }

    scale = []
    for capacity in (4, 8):
        rows, _ = mod.load_structure(root, capacity=capacity, limit=args.limit,
                                     min_gpus=args.min_gpus)
        for size in (8, 16, 24, 32):
            windows = make_windows(rows, size, capacity, args.windows)
            shortest = [compact(run(j, "shortest", capacity=capacity)) for j in windows]
            release = [compact(run(j, "release_set", capacity=capacity)) for j in windows]
            scale.append({
                "capacity": capacity, "window_size": size,
                "window_count": len(windows),
                "shortest_mean_jct_us": mean(shortest, "mean_jct_us"),
                "release_set_mean_jct_us": mean(release, "mean_jct_us"),
                "shortest_mean_waiting_us": mean(shortest, "mean_waiting_us"),
                "release_set_mean_waiting_us": mean(release, "mean_waiting_us"),
                "paired_jct_difference_us": statistics.mean([a["mean_jct_us"] - b["mean_jct_us"]
                                                   for a, b in zip(release, shortest)])
            })

    output = {
        "schema_version": 1,
        "source": str(root.resolve()),
        "data_audit": audit,
        "fixed_source_semantics": "only job/task arrival and GPU request structure; end_time fields unused as duration",
        "synthetic_profile": "same stable job-id profile and serialized aggregate ring payload model as step 19",
        "ablation_parameters": {"capacity": 8, "window_size": 24, "k": 6, "l": 2,
                                "normal_max_wait_us": 250.0,
                                "no_prediction_compute_us": 100.0,
                                "no_prediction_post_us": 16.0},
        "ablation": ablation,
        "scale_and_capacity": scale,
        "boundary": "synthetic scheduling ablation and scale check; not real GPU, NCCL, TCP, NS-3, or Accel-Sim timing"
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
