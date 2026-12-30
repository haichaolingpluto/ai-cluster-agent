#!/usr/bin/env python3
"""Run all paired development windows, retaining replayable traces and independent timings."""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_scale import PARAMETERS, POLICIES, load_development, sha, write_json


def run_window(item, out):
    scenario, index, jobs = item
    data = dict(scenario=scenario, window=index, runs={})
    timings = {}
    for policy in POLICIES:
        result = FairEngine(jobs, policy=policy, **PARAMETERS).run()
        # Timings include both search pools for diagnostics. Never enter simulated time.
        timings[policy] = {k: result["metrics"].pop(k) for k in ("host_decision_ns", "max_host_decision_ns")}
        for decision in result["audit"]:
            decision.pop("host_decision_ns")
        data["runs"][policy] = result
    path = out / f"{scenario}-{index:03}.json.gz"
    with gzip.GzipFile(path, "xb", compresslevel=1, mtime=0) as stream:
        stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
    return path.name, sha(path), timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tasks = list(load_development(args.inputs))
    args.output.mkdir(parents=True)
    files, timings = {}, {}
    # Run long windows first so the last workers finish close together.
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for name, digest, times in executor.map(partial(run_window, out=args.output), reversed(tasks)):
            files[name], timings[name] = digest, times
            print(f"{len(files)}/{len(tasks)} {name}", flush=True)
    write_json(args.output / "host-timings.json", timings)
    write_json(args.output / "traces.json", dict(split="development", benchmark_sha256=sha(Path(__file__)),
               manifest_sha256=sha(args.inputs / "audit.json"), files=files))


if __name__ == "__main__":
    main()
