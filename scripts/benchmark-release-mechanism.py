#!/usr/bin/env python3
"""Step 32: preregistered synthetic mechanism stress suite for release_set.

This is a deliberately synthetic workload family. It tests whether owner-guided
candidate generation helps when waiting jobs expose one-owner versus two-owner
blocking and symmetric versus asymmetric owner service. It does not represent a
real cluster trace or hardware timing.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_search import Job

CAPACITY = 16
WINDOWS_PER_CELL = 20
POLICIES = ("inherit", "release_set", "search_all")
CELLS = tuple((overlap, service) for overlap in ("one_owner", "two_owner")
              for service in ("symmetric", "asymmetric"))
PARAMETERS = dict(capacity=CAPACITY, bandwidth=4096.0, chunk_bytes=16384,
                  latency=0.5, max_wait=250.0, k=6, l=2, epsilon=0.0,
                  rollout_budget=13, rollout_event_budget=200000,
                  skip_forced=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def make_jobs(overlap, service, seed):
    """Generate one paired 48-job cell from a fixed, outcome-blind recipe."""
    if (overlap, service) not in CELLS:
        raise ValueError("unknown mechanism cell")
    rng = random.Random(320000 + seed)
    jobs = []
    # Eight two-GPU jobs fill the capacity and form stable GPU owner groups.
    # Their IDs put groups 6 and 7 beyond the plain search's first four singles.
    for owner in range(8):
        if service == "symmetric":
            input_bytes = 32768
        elif owner == 6:
            input_bytes = 65536
        elif owner == 7:
            input_bytes = 8192
        else:
            input_bytes = 32768
        input_bytes += 1024 * rng.randrange(0, 3)
        placement = (2 * owner, 2 * owner + 1)
        jobs.append(Job(f"s{seed:02}-owner-{owner}", 0.0, placement,
                        12.0, 1.0, input_bytes, 12.0, 1.0))

    # Every queued job requests two GPUs. In the two-owner cell, the head job
    # spans owners 6 and 7 and is followed by a declared burst of owner-6 work.
    # In the one-owner control, every queued job is contained in one owner group.
    placements = []
    if overlap == "two_owner":
        placements.append((12, 13, 14, 15))
        placements.extend([(12, 13)] * 20)
        placements.extend([(14, 15)] * 10)
        placements.extend([(2 * (i % 6), 2 * (i % 6) + 1) for i in range(9)])
    else:
        placements.extend([(2 * (i % 8), 2 * (i % 8) + 1) for i in range(40)])
    for index, placement in enumerate(placements):
        input_bytes = 8192 + 1024 * rng.randrange(0, 3)
        compute = 4.0 + float(rng.randrange(0, 3))
        jobs.append(Job(f"s{seed:02}-queue-{index:02}", 1.0, placement,
                        compute, 1.0, input_bytes, compute, 1.0))
    if len(jobs) != 48:
        raise AssertionError("generator did not produce 48 jobs")
    return jobs


def job_dict(job):
    return dict(id=job.id, arrival_us=job.arrival_us,
                placement=list(job.placement), compute_us=job.compute_us,
                post_us=job.post_us, input_bytes_per_rank=job.input_bytes_per_rank,
                predicted_compute_us=job.predicted_compute_us,
                predicted_post_us=job.predicted_post_us)


def job_from_dict(row):
    return Job(**{**row, "placement": tuple(row["placement"])})


def validate_trajectory(result):
    if result["metrics"]["completed"] != 48 or len(result["jobs"]) != 48:
        raise AssertionError("incomplete job completion")
    owners, active_link = {}, None
    for event in result["events"]:
        kind, job = event["event"], event.get("job")
        if kind == "admit":
            for gpu in event["placement"]:
                if gpu in owners:
                    raise AssertionError("overlapping GPU lease")
                owners[gpu] = job
        elif kind == "release":
            for gpu, owner in list(owners.items()):
                if owner == job:
                    del owners[gpu]
            if not any(row["id"] == job for row in result["jobs"]):
                raise AssertionError("release of unknown job")
        elif kind == "send":
            if active_link is not None:
                raise AssertionError("overlapping link sends")
            active_link = (job, event["bytes"])
        elif kind == "receive":
            if active_link != (job, event["bytes"]):
                raise AssertionError("send/receive mismatch")
            active_link = None
    if owners or active_link is not None:
        raise AssertionError("resources remain occupied after completion")


def features(result):
    rows = result["audit"]
    decisions = multi_ready = two_ready_owner = 0
    for row in rows:
        snap = row["snapshot"]
        states = snap["jobs"]
        ready = {job for job, state in states.items() if state["phase"] == "ready"}
        if len(ready) > 1:
            multi_ready += 1
        owner_map = {int(gpu): job for gpu, job in snap["owners"].items()}
        two = False
        waiting = sorted((job for job, state in states.items()
                          if state["phase"] == "queued"),
                         key=lambda job: (states[job]["arrival_us"], job))
        for job in waiting[:6]:
            owners = {owner_map[gpu] for gpu in states[job]["placement"]
                      if gpu in owner_map}
            if len(owners.intersection(ready)) >= 2:
                two = True
                break
        two_ready_owner += int(two and len(ready) > 1)
        decisions += 1
    return dict(decisions=decisions, multi_ready=multi_ready,
                multi_ready_rate=multi_ready / decisions if decisions else 0.0,
                two_ready_owner=two_ready_owner,
                two_ready_owner_rate=two_ready_owner / decisions if decisions else 0.0)


def bootstrap(values, seed=32, draws=10000):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [means[int(0.025 * draws)], means[int(0.975 * draws)]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    input_dir, result_dir = out / "input", out / "results"
    input_dir.mkdir()
    result_dir.mkdir()

    dataset = []
    for overlap, service in CELLS:
        for seed in range(WINDOWS_PER_CELL):
            dataset.append(dict(overlap=overlap, service=service, seed=seed,
                                jobs=[job_dict(j) for j in make_jobs(overlap, service, seed)]))
    inputs_path = input_dir / "windows.json"
    inputs_path.write_text(json.dumps(dataset, separators=(",", ":"), allow_nan=False) + "\n")
    protocol = dict(step=32, type="synthetic_mechanism_stress", cells=[
        dict(overlap=o, service=s, windows=WINDOWS_PER_CELL) for o, s in CELLS],
        input_sha256=sha(inputs_path), capacity=CAPACITY, jobs_per_window=48,
        policies=list(POLICIES), parameters=PARAMETERS,
        generator="Eight initial two-GPU owners; forty queued two-GPU jobs. The declared factors are one-owner versus two-owner blocking and symmetric versus asymmetric service. All cells and seeds are retained.",
        generation_seed="Python random.Random(320000 + seed); each paired cell uses the same seed.",
        candidate_protocol="FairEngine release_set/search_all use the same per-decision candidate count cap 13; inherit is a simple baseline.",
        model_boundary="CPU/synthetic event model; virtual GPU IDs, one serialized aggregate ring-payload link; no hardware timing or real cluster trace.")
    protocol_path = out / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")

    summary = []
    window_rows = []
    for entry in dataset:
        jobs = [job_from_dict(row) for row in entry["jobs"]]
        runs = {}
        for policy in POLICIES:
            engine = FairEngine(jobs, policy=policy, **PARAMETERS, record=True)
            result = engine.run()
            validate_trajectory(result)
            runs[policy] = result
        feat = features(runs["inherit"])
        for policy, result in runs.items():
            window_rows.append(dict(overlap=entry["overlap"], service=entry["service"],
                seed=entry["seed"], policy=policy,
                mean_jct_us=result["metrics"]["mean_jct_us"],
                p95_jct_us=sorted(j["jct_us"] for j in result["jobs"])[45],
                makespan_us=result["metrics"]["makespan_us"],
                decisions=feat["decisions"], multi_ready=feat["multi_ready"],
                multi_ready_rate=feat["multi_ready_rate"],
                two_ready_owner=feat["two_ready_owner"],
                two_ready_owner_rate=feat["two_ready_owner_rate"]))
        for reference in ("inherit", "search_all"):
            delta = runs["release_set"]["metrics"]["mean_jct_us"] - runs[reference]["metrics"]["mean_jct_us"]
            summary.append(dict(overlap=entry["overlap"], service=entry["service"], seed=entry["seed"],
                reference=reference, delta_jct_us=delta,
                release_set_jct_us=runs["release_set"]["metrics"]["mean_jct_us"],
                reference_jct_us=runs[reference]["metrics"]["mean_jct_us"]))
        name = f"{entry['overlap']}-{entry['service']}-{entry['seed']:02}.json.gz"
        payload = dict(overlap=entry["overlap"], service=entry["service"], seed=entry["seed"],
                       features=feat, runs={p: {k: v for k, v in r.items() if k != "audit"}
                                           for p, r in runs.items()})
        with gzip.GzipFile(result_dir / name, "xb", compresslevel=1, mtime=0) as stream:
            stream.write(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode())
        print(f"{len([r for r in summary if r['reference']=='inherit'])}/{len(dataset)} {name}", flush=True)

    def write_csv(path, rows):
        with path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    window_path = out / "windows.csv"
    contrasts_path = out / "contrasts.csv"
    write_csv(window_path, window_rows)
    write_csv(contrasts_path, summary)

    cell_summary = []
    for overlap, service in CELLS:
        for reference in ("inherit", "search_all"):
            values = [r["delta_jct_us"] for r in summary
                      if r["overlap"] == overlap and r["service"] == service and r["reference"] == reference]
            cell_summary.append(dict(overlap=overlap, service=service, reference=reference,
                windows=len(values), mean_delta_jct_us=statistics.mean(values),
                ci95_low=bootstrap(values)[0], ci95_high=bootstrap(values)[1],
                wins=sum(x < -1e-9 for x in values), ties=sum(abs(x) <= 1e-9 for x in values),
                losses=sum(x > 1e-9 for x in values)))
    aggregate_path = out / "cell-summary.csv"
    write_csv(aggregate_path, cell_summary)
    verification = dict(inputs=sha(inputs_path), protocol=sha(protocol_path),
                        windows=len(dataset), policy_runs=len(dataset) * len(POLICIES),
                        rows=len(window_rows), contrasts=len(summary),
                        all_trajectories_completed=True, gpu_lease_and_link_checks=True,
                        windows_csv=sha(window_path), contrasts_csv=sha(contrasts_path),
                        cell_summary=sha(aggregate_path))
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(cell_summary, indent=2))


if __name__ == "__main__":
    main()
