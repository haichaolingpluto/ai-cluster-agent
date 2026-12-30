#!/usr/bin/env python3
"""Run the step 27 design with fresh window-local score caches."""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ai_cluster_agent.release_attribution import (CAPS, INPUT_SHA, PRIOR, SOURCE, TRACE_SHA,
    VARIANTS, run_variant, tasks, trace_manifest)
from ai_cluster_agent.release_scale import sha, write_json


def run_window(item, expected, output, reverse):
    scenario, index, jobs = item
    filename = f"{scenario}-{index:03}.json.gz"
    previous = SOURCE/"primary"/filename
    if sha(previous) != expected:
        raise ValueError("step 26 evidence changed")
    cache, runs = {}, {}
    for variant in reversed(VARIANTS) if reverse else VARIANTS:
        runs[variant] = run_variant(jobs, variant, cache)
    # Read past results only after completing the new decisions.
    with gzip.open(previous) as f:
        historical = json.load(f)["runs"]
    for variant in PRIOR:
        if json.loads(json.dumps(runs[variant])) != historical[variant]:
            raise ValueError(f"step 26 replay mismatch: {filename} {variant}")
    data = dict(scenario=scenario, window=index, runs={v:runs[v] for v in VARIANTS},
                unique_predictions=len(cache))
    with gzip.GzipFile(output/filename, "xb", compresslevel=1, mtime=0) as stream:
        stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
    return filename, sha(output/filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    items = list(tasks())
    previous = trace_manifest()
    # More expensive workloads first. No outcome-dependent task selection.
    items.sort(key=lambda item: sum(j.payload_bytes for j in item[2])*len(item[2]), reverse=True)
    files = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_window, item, previous[f"{item[0]}-{item[1]:03}.json.gz"],
                               args.output, args.reverse) for item in items]
        for future in as_completed(futures):
            name, digest = future.result()
            files[name] = digest
            print(f"{len(files)}/{len(items)} {name}", flush=True)
    write_json(args.output/"traces.json", dict(split="development", inputs=INPUT_SHA, prior=TRACE_SHA,
        variants=VARIANTS, caps=CAPS, files=dict(sorted(files.items())),
        code_sha256={str(p):sha(p) for p in (Path(__file__),Path("src/ai_cluster_agent/release_attribution.py"))}))


if __name__ == "__main__":
    main()
