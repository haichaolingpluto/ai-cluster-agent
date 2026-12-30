"""Step 29. Preserve step-28 decisions while timing each strategy independently."""
import argparse
import csv
import gc
import gzip
import json
import os
import platform
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from ai_cluster_agent.release_budget import Projection, inputs
from ai_cluster_agent.release_cost import (MODES, OLD_SCRIPT, STAGES, Profile, TimedProjection,
                                           load_control, verify)
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

PRIOR = Path("runs/release-budget-step28")
PAIRED_HASH = "548ed41c7832fac8bcfd7bdd92daf62db8b1a61f8cc4315911ed7f9c8c862ce6"
SOURCES = [Path("scripts/benchmark-release-cost.py"), Path("src/ai_cluster_agent/release_cost.py")]
BATCHES = {"diagnosis": [(32, 5)], "optimization": [(32, 5), (8, 5), (16, 5), (32, 3), (32, 13)]}


def history():
    previous = checked_json(PRIOR/"paired/verification.json", PAIRED_HASH)
    check(sha(OLD_SCRIPT) == previous["code"] and sha(PRIOR/"paired/windows.csv") ==
          previous["windows_sha256"], "previous experiment changed")
    meta = checked_json(PRIOR/"primary/traces.json", previous["trace"])
    protocol = checked_json(PRIOR/"primary/protocol.json", meta["protocol"])
    for name, digest in protocol["code"].items():
        check(sha(Path(name)) == digest, "step 28 code changed")
    for f, k in (("projection.so", "library"), ("development.json", "development")):
        check(sha(PRIOR/"primary"/f) == protocol[k], "step 28 inputs/library changed")
    with (PRIOR/"paired/windows.csv").open() as f:
        old = {(int(r["gpu"]), int(r["window"]), r["variant"]): r
               for r in csv.DictReader(f) if r["pruned"] == "1"}
    return meta["files"], old


def run_batch(args):
    cpu, workload, purpose, rounds, hashes, previous, out = args
    os.sched_setaffinity(0, {cpu})
    control = load_control().Pruned
    if purpose == "optimization":
        from ai_cluster_agent.release_cost_fast import Fast, STEPS
    library = PRIOR/"primary/projection.so"
    project, timed = Projection(library), TimedProjection(library)
    rows, files = [], {}
    for c, b, i, jobs in workload:
        path = PRIOR/"primary"/f"gpu{c:02}-{i:03}.json.gz"
        check(sha(path) == hashes[path.name], "changed reference")
        with gzip.open(path) as f:
            frozen = json.load(f)["runs"]
        controls = [(x, x, "old") for x in MODES]
        if purpose == "diagnosis":
            controls += [(x, y, "profile") for x in MODES for y in MODES]
        else:
            controls += [(x, x, method) for method in STEPS for x in MODES]
        refs = {}
        for mode in MODES:
            policy = f"{mode}_{b}"
            warmup = control(jobs, c, policy, project).run()
            verify(warmup, frozen[policy], jobs)
            prior = previous[c, i, policy]
            check(int(prior["evaluations"]) == warmup["metrics"]["candidate_evaluations"]
                  and float(prior["mean_jct_us"]) == warmup["metrics"]["mean_jct_us"],
                  "paired reference changed")
            refs[mode] = warmup
        rng = random.Random(290000 + 1000*c + 100*b + i)
        gc.collect()
        gc.disable()
        samples = []
        try:
            for trial in range(rounds):
                if trial % 2:
                    controls.reverse()
                else:
                    rng.shuffle(controls)
                for position, (mode, driver, method) in enumerate(controls):
                    policy = f"{mode}_{b}"
                    if method == "old":
                        engine = control(jobs, c, policy, project)
                    elif method == "profile":
                        engine = Profile(jobs, c, policy, timed, control, driver)
                    else:
                        engine = Fast(jobs, c, policy, project, method)
                    result = engine.run()
                    ref = refs[driver]
                    check(all(result[k] == ref[k] for k in ("jobs", "events", "decisions")),
                          f"changed decisions: {c} {i} {b} {method} {mode} {driver}")
                    wall, thread = zip(*engine.times)
                    row = dict(gpu=c, budget=b, window=i, cpu=cpu, trial=trial, position=position,
                               policy=mode, driver=driver, method=method, decisions=len(wall),
                               wall_ns=sum(wall), thread_ns=sum(thread),
                               hits=getattr(engine, "hits", 0),
                               mean_jct_us=ref["metrics"]["mean_jct_us"])
                    if method == "profile":
                        s = engine.samples
                        columns = list(zip(*s))
                        row.update(multi=sum(n > 1 for n in columns[0]),
                                   calls=columns[1].count("scored"), scores=sum(columns[5]),
                                   jobs_seen=sum(r[2] for r in s if r[0] > 1),
                                   jobs_packed=sum(r[2] for r in s if r[5]),
                                   chunks_scored=sum(r[3]*r[5] for r in s),
                                   work=sum(columns[6]),
                                   **{k:sum(t) for k, t in zip(STAGES, columns[7:], strict=True)})
                        check(sum(row[k] for k in STAGES) == row["wall_ns"], "time mismatch")
                        if mode == driver:
                            check(row["scores"] == ref["metrics"]["candidate_evaluations"], "bad counts")
                    else:
                        row.update(multi=sum(d[1] > 1 for d in result["decisions"]),
                                   calls=sum(bool(d[4]) for d in result["decisions"]),
                                   scores=sum(len(d[4]) for d in result["decisions"]))
                    rows.append(row)
                    samples.append([trial, mode, driver, method, engine.times,
                                    getattr(engine, "samples", [])])
        finally:
            gc.enable()
        path = out/f"gpu{c:02}-b{b:02}-{i:03}.json.gz"
        with gzip.GzipFile(path, "xb", mtime=0, compresslevel=1) as f:
            f.write(json.dumps(samples, separators=(",", ":")).encode())
        files[path.name] = sha(path)
        print(cpu, path.name, len(samples), flush=True)
    return rows, files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=BATCHES, required=True)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--cpus", default="4,10")
    args = parser.parse_args()
    cpus = list(map(int, args.cpus.split(",")))
    check(len(set(cpus)) == len(cpus) and set(cpus) <= os.sched_getaffinity(0), "unavailable CPUs")
    check(args.rounds >= 3 and args.rounds % 2 == 1, "use an odd number of rounds >= 3")
    hashes, previous = history()
    out, purpose = args.output, args.experiment
    out.mkdir(parents=True)
    sources = list(SOURCES)
    if purpose == "optimization":
        sources.append(Path("src/ai_cluster_agent/release_cost_fast.py"))
    code = {str(p): sha(p) for p in sources}
    info = dict(experiment=purpose, grid=BATCHES[purpose], cpus=cpus, rounds=args.rounds,
                python=platform.python_version(), previous=PAIRED_HASH, code=code,
                profile_columns=["ready_count", "reason", "jobs", "chunks", "pool", "scores",
                                 "work", *STAGES], stage_units="ns", split="development")
    protocol = write_json(out/"protocol.json", info)
    jobs = {(c, i): js for c, i, js in inputs()}
    batches = [[] for _ in cpus]
    for c, b in BATCHES[purpose]:
        indices = list(range(20))
        random.Random(29+c+b).shuffle(indices)
        for k, i in enumerate(indices):
            # Reuse step 28 CPU assignment for each window on this machine.
            old_cpu = int(previous[c, i, f"plain_{b}"]["cpu"])
            dest = cpus.index(old_cpu) if old_cpu in cpus else k % len(cpus)
            batches[dest].append((c, b, i, jobs[c, i]))
    work = [(cpu, items, purpose, args.rounds, hashes, previous, out)
            for cpu, items in zip(cpus, batches)]
    rows, files = [], {}
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        for block, digests in pool.map(run_batch, work):
            rows.extend(block)
            files.update(digests)
    check(len(files) == 20*len(BATCHES[purpose]), "incomplete grid")
    with (out/"trials.csv").open("x") as f:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    check(all(sha(Path(p)) == h for p, h in code.items()), "benchmark changed mid-run")
    write_json(out/"verification.json", dict(protocol=protocol, trials=sha(out/"trials.csv"),
               matched_runs=len(rows), matched_decisions=sum(r["decisions"] for r in rows),
               files=files))


if __name__ == "__main__":
    main()
