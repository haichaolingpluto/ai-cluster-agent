"""Measure uncached, single-policy choices on the scaled development profile."""
import argparse
import gc
import gzip
import json
import os
import platform
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import get_clock_info

from ai_cluster_agent.release_attribution import INPUT_SHA
from ai_cluster_agent.release_budget import (BUDGETS, CAPACITIES, P, REPEATS, TOLERANCES,
    VARIANTS, BudgetEngine, Projection, inputs)
from ai_cluster_agent.release_scale import sha, write_json

CPP = Path("src/ai_cluster_agent/release_projection.cpp")
FLAGS = ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
         "-shared", "-fPIC"]
SOURCES = [Path("scripts/benchmark-release-budget.py"), CPP] + [
    Path(f"src/ai_cluster_agent/release_{name}.py") for name in
    ("budget", "search", "attribution", "scale", "fair")]


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def measure(cpu, batch, out):
    os.sched_setaffinity(0, {cpu})
    projection = Projection(out/"projection.so")
    files = {}
    for capacity, index, jobs in batch:
        # All variants for this window run on this same logical processor.
        seed = capacity * 1000 + index
        order = list(VARIANTS)
        random.Random(seed).shuffle(order)
        runs, timings, schedule = {}, {v: [] for v in VARIANTS}, []
        BudgetEngine(jobs, capacity, "plain_13", projection).run()
        gc.collect()
        gc.disable()
        try:
            for repeat in range(REPEATS):
                offset = repeat * len(order) // REPEATS
                rotated = order[offset:] + order[:offset]
                if repeat % 2:
                    rotated.reverse()
                schedule.append(rotated)
                for variant in rotated:
                    engine = BudgetEngine(jobs, capacity, variant, projection)
                    trace = engine.run()
                    if runs.setdefault(variant, trace) != trace:
                        raise ValueError(f"nondeterministic trace {seed} {variant}")
                    timings[variant].append(engine.times)
        finally:
            gc.enable()
        data = dict(capacity=capacity, window=index, cpu=cpu, schedule=schedule,
                    runs=runs, timing_wall_cpu_ns=timings)
        path = out/f"gpu{capacity:02}-{index:03}.json.gz"
        with gzip.GzipFile(path, "xb", compresslevel=1, mtime=0) as f:
            f.write(encode(data))
        files[path.name] = sha(path)
        print(path.name, "cpu", cpu, "repeats", REPEATS, flush=True)
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpus", default="2,4,6,8,10,12")
    args = parser.parse_args()
    out = args.output
    cpus = list(map(int, args.cpus.split(",")))
    if len(set(cpus)) != len(cpus) or set(cpus) - os.sched_getaffinity(0):
        raise ValueError("require distinct available CPUs")
    items = list(inputs())
    if len(items) != 60:
        raise ValueError("expected 20 windows per capacity")
    out.mkdir(parents=True)
    subprocess.run([*FLAGS, str(CPP), "-o", str(out/"projection.so")], check=True)
    frozen = [dict(capacity=c, window=i, jobs=[asdict(j) for j in js]) for c, i, js in items]
    digest = write_json(out/"development.json", frozen)
    protocol = dict(split="development", scenario="w48-x1", inputs=INPUT_SHA, development=digest,
                    parameters_except_capacity_and_cap=P, capacities=CAPACITIES, budgets=BUDGETS,
                    variants=VARIANTS, repeats=REPEATS, reference="plain_13", tolerance_pct=1.,
                    sensitivity_pct=TOLERANCES, cpus=cpus, python=platform.python_version(),
                    platform=platform.platform(), compile=FLAGS, library=sha(out/"projection.so"),
                    compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                    clocks={k:vars(get_clock_info(k)) for k in ("perf_counter", "thread_time")},
                    code={str(p): sha(p) for p in SOURCES})
    protocol_sha = write_json(out/"protocol.json", protocol)
    files = {}
    # Shuffle within each capacity before balanced distribution across workers.
    batches = [[] for _ in cpus]
    for cap in CAPACITIES:
        subset = [item for item in items if item[0] == cap]
        random.Random(cap).shuffle(subset)
        for i, item in enumerate(subset):
            batches[(i + 2 * CAPACITIES.index(cap)) % len(cpus)].append(item)
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        futures = [pool.submit(measure, cpu, batch, out) for cpu, batch in zip(cpus, batches)]
        for future in as_completed(futures):
            files.update(future.result())
    if len(files) != len(items):
        raise ValueError("missing window")
    write_json(out/"traces.json", dict(protocol=protocol_sha, files=dict(sorted(files.items()))))


if __name__ == "__main__":
    main()
