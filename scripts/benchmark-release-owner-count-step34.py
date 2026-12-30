#!/usr/bin/env python3
"""Step 34: preregistered 1/2/3-owner mechanism-stress grid.

The full 3 x 2 x 2 grid is frozen before any policy is evaluated. It is an
exploratory CPU/synthetic stress benchmark, not a production trace. Each cell
is retained, including cells where RSCS loses to the same-budget search.
"""
import argparse
import csv
import gzip
import hashlib
import json
import random
import statistics
from pathlib import Path

from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_search import Engine, Job


OWNER_COUNTS = (1, 2, 3)
SERVICES = ("symmetric", "asymmetric")
PRESSURES = ("focused", "distributed")
CELLS = tuple((owners, service, pressure)
              for owners in OWNER_COUNTS
              for service in SERVICES
              for pressure in PRESSURES)
SEEDS_PER_CELL = 20
POLICIES = ("fifo", "shortest", "gpu_release", "inherit", "release_set", "search_all")
CAPACITY = 24
INITIAL_OWNERS = 12
JOBS_PER_WINDOW = 48
PARAMETERS = dict(capacity=CAPACITY, bandwidth=4096.0, chunk_bytes=16384,
                  latency=0.5, max_wait=250.0, k=6, l=3, epsilon=0.0,
                  rollout_budget=7, rollout_event_budget=200000,
                  skip_forced=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def target_sets(owner_count):
    """Six queued jobs expose exactly six guided non-default candidates."""
    if owner_count == 1:
        return [(i,) for i in range(6, 12)]
    if owner_count == 2:
        pairs = ((6, 7), (8, 9), (10, 11))
        return [pair for pair in pairs for _ in range(2)]
    if owner_count == 3:
        triple = (9, 10, 11)
        return [triple] * 6
    raise ValueError("owner count must be 1, 2, or 3")


def follower_owners(owner_count, pressure):
    targets = sorted({owner for group in target_sets(owner_count) for owner in group})
    others = [owner for owner in range(INITIAL_OWNERS) if owner not in targets]
    if pressure == "distributed":
        return [index % INITIAL_OWNERS for index in range(30)]
    if pressure != "focused":
        raise ValueError("unknown queue pressure")
    # 24/30 followers use groups that occur in the first-six blocked jobs;
    # the remaining six are distributed across other groups.
    focus = [targets[index % len(targets)] for index in range(24)]
    tail = [others[index % len(others)] for index in range(6)] if others else []
    return focus + tail


def make_jobs(owner_count, service, pressure, seed):
    if (owner_count, service, pressure) not in CELLS:
        raise ValueError("unknown stress cell")
    rng = random.Random(340000 + seed)
    jobs = []
    for owner in range(INITIAL_OWNERS):
        input_bytes = 32768
        if service == "asymmetric":
            # Fixed, outcome-blind three-level service profile on target groups.
            input_bytes = {9: 8192, 10: 32768, 11: 65536}.get(owner, 32768)
        input_bytes += 1024 * rng.randrange(0, 3)
        jobs.append(Job(f"s{seed:02}-owner-{owner:02}", 0.0,
                        (2 * owner, 2 * owner + 1), 12.0, 1.0,
                        input_bytes, 12.0, 1.0))

    queued_groups = target_sets(owner_count)
    queued_groups.extend((owner,) for owner in follower_owners(owner_count, pressure))
    if len(queued_groups) != 36:
        raise AssertionError("expected 36 queued jobs")
    for index, group in enumerate(queued_groups):
        placement = tuple(gpu for owner in group for gpu in (2 * owner, 2 * owner + 1))
        input_bytes = 8192 + 1024 * rng.randrange(0, 3)
        compute = 4.0 + float(rng.randrange(0, 3))
        jobs.append(Job(f"s{seed:02}-queue-{index:02}", 1.0, placement,
                        compute, 1.0, input_bytes, compute, 1.0))
    if len(jobs) != JOBS_PER_WINDOW:
        raise AssertionError("generator did not create 48 jobs")
    # The first six blocked jobs must expose six unique owner-order candidates.
    exposed = []
    for group in queued_groups[:6]:
        from itertools import permutations
        exposed.extend(permutations(tuple(f"s{seed:02}-owner-{owner:02}" for owner in group)))
    if len(set(exposed)) != 6:
        raise AssertionError("first six jobs must expose exactly six unique orders")
    return jobs


def job_dict(job):
    return dict(id=job.id, arrival_us=job.arrival_us, placement=list(job.placement),
                compute_us=job.compute_us, post_us=job.post_us,
                input_bytes_per_rank=job.input_bytes_per_rank,
                predicted_compute_us=job.predicted_compute_us,
                predicted_post_us=job.predicted_post_us)


def job_from_dict(row):
    return Job(**{**row, "placement": tuple(row["placement"])})


def validate_trajectory(result):
    if result["metrics"]["completed"] != JOBS_PER_WINDOW or len(result["jobs"]) != JOBS_PER_WINDOW:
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


def make_engine(jobs, policy):
    if policy in {"release_set", "search_all"}:
        return FairEngine(jobs, policy=policy, record=True, **PARAMETERS)
    base = {key: value for key, value in PARAMETERS.items()
            if key not in {"rollout_budget", "rollout_event_budget", "skip_forced"}}
    return Engine(jobs, policy=policy, record=True, **base)


def metric_row(entry, policy, result):
    jcts = sorted(job["jct_us"] for job in result["jobs"])
    return dict(owner_count=entry["owner_count"], service=entry["service"],
                pressure=entry["pressure"], seed=entry["seed"], policy=policy,
                mean_jct_us=result["metrics"]["mean_jct_us"],
                p95_jct_us=jcts[45], makespan_us=result["metrics"]["makespan_us"])


def write_csv(path, rows):
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_mean(values, seed, draws=10000):
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values)))
                     for _ in range(draws))
    return samples[int(0.025 * draws)], samples[int(0.975 * draws)]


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

    dataset = [dict(owner_count=owners, service=service, pressure=pressure, seed=seed,
                    jobs=[job_dict(job) for job in make_jobs(owners, service, pressure, seed)])
               for owners, service, pressure in CELLS for seed in range(SEEDS_PER_CELL)]
    input_path = input_dir / "windows.json"
    input_path.write_text(json.dumps(dataset, separators=(",", ":"), allow_nan=False) + "\n")
    protocol = dict(step=34, type="synthetic_owner_count_mechanism_stress",
                    cells=[dict(owner_count=o, service=s, pressure=p, windows=SEEDS_PER_CELL)
                           for o, s, p in CELLS], input_sha256=sha(input_path),
                    capacity=CAPACITY, initial_owner_jobs=INITIAL_OWNERS,
                    queued_jobs=JOBS_PER_WINDOW-INITIAL_OWNERS,
                    first_six_queue_design=("Each of the first six queued jobs is blocked by the declared owner count. Their owner-order candidate union is exactly six unique non-default orders in every cell."),
                    pressure_design=("focused: 24 of the remaining 30 queued jobs use owner groups exposed by the first six jobs and six use other groups; distributed: cycle over all 12 groups."),
                    service_design=("symmetric: 32768 bytes/rank for each initial owner before paired seed jitter; asymmetric: owner 09=8192, owner 10=32768, owner 11=65536, others=32768 before the same jitter."),
                    seed_rule="Python random.Random(340000 + seed); identical seed values are paired across all 12 cells; this seed range is separate from step 32.",
                    policies=list(POLICIES), parameters=PARAMETERS,
                    candidate_fairness="FairEngine release_set/search_all share l=3, rollout_budget=7, scorer, prediction, event limits and aging; every decision's actual pool sizes are audited and must match.",
                    model_boundary="CPU/synthetic fixed-placement event model with virtual GPUs and one serialized aggregate ring-payload link; no hardware timing or production trace.")
    protocol_path = out / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")

    metric_rows, candidate_rows = [], []
    for index, entry in enumerate(dataset):
        jobs = [job_from_dict(row) for row in entry["jobs"]]
        for policy in POLICIES:
            result = make_engine(jobs, policy).run()
            validate_trajectory(result)
            metric_rows.append(metric_row(entry, policy, result))
            if policy in {"release_set", "search_all"}:
                audit = result["audit"]
                evaluated, mismatches, counts = 0, 0, []
                for decision in audit:
                    pools = decision.get("pools", {})
                    if not pools:
                        continue
                    evaluated += 1
                    left = pools["release_set"]["attempts"]
                    right = pools["search_all"]["attempts"]
                    mismatches += int(left != right)
                    counts.append(left)
                if mismatches:
                    raise AssertionError("matched candidate budget diverged")
                candidate_rows.append(dict(owner_count=entry["owner_count"],
                                           service=entry["service"], pressure=entry["pressure"],
                                           seed=entry["seed"], policy=policy,
                                           evaluated_search_decisions=evaluated,
                                           candidate_count_mismatches=mismatches,
                                           mean_candidates_per_search_decision=(statistics.mean(counts) if counts else 0.0),
                                           exact_seven_rate=(sum(count == 7 for count in counts)/len(counts) if counts else 0.0)))
            name = (f"owners{entry['owner_count']}-{entry['service']}-{entry['pressure']}-"
                    f"{entry['seed']:02}-{policy}.json.gz")
            payload = dict(owner_count=entry["owner_count"], service=entry["service"],
                           pressure=entry["pressure"], seed=entry["seed"], policy=policy,
                           result={key: value for key, value in result.items() if key != "audit"})
            with gzip.GzipFile(result_dir / name, "xb", compresslevel=1, mtime=0) as stream:
                stream.write(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode())
        print(f"{index + 1}/{len(dataset)}", flush=True)

    windows_path = out / "windows.csv"
    write_csv(windows_path, metric_rows)
    candidate_path = out / "candidate-budget-audit.csv"
    write_csv(candidate_path, candidate_rows)

    dimensions = ("owner_count", "service", "pressure")
    cell_keys = sorted({tuple(row[key] for key in dimensions) for row in metric_rows})
    cell_rows, contrast_rows = [], []
    metric_keys = ("mean_jct_us", "p95_jct_us", "makespan_us")
    refs = tuple(policy for policy in POLICIES if policy != "release_set")
    for cell_index, cell in enumerate(cell_keys):
        base_filter = lambda row: tuple(row[key] for key in dimensions) == cell
        for policy in POLICIES:
            block = [row for row in metric_rows if base_filter(row) and row["policy"] == policy]
            cell_rows.append(dict(owner_count=cell[0], service=cell[1], pressure=cell[2],
                                  policy=policy, windows=len(block),
                                  **{key: statistics.mean(row[key] for row in block) for key in metric_keys}))
        for reference in refs:
            left = {row["seed"]: row for row in metric_rows
                    if base_filter(row) and row["policy"] == "release_set"}
            right = {row["seed"]: row for row in metric_rows
                     if base_filter(row) and row["policy"] == reference}
            for metric in metric_keys:
                diffs = [left[seed][metric] - right[seed][metric] for seed in sorted(left)]
                ci_low, ci_high = bootstrap_mean(diffs, seed=3400 + 10*cell_index + metric_keys.index(metric))
                bmean = statistics.mean(right[seed][metric] for seed in sorted(right))
                dmean = statistics.mean(diffs)
                contrast_rows.append(dict(owner_count=cell[0], service=cell[1], pressure=cell[2],
                                          reference=reference, metric=metric, windows=len(diffs),
                                          delta_rscs_minus_reference=dmean,
                                          reduction_percent=(-100*dmean/bmean if bmean else 0.0),
                                          paired_bootstrap_ci95_low=ci_low,
                                          paired_bootstrap_ci95_high=ci_high,
                                          wins=sum(value < -1e-9 for value in diffs),
                                          ties=sum(abs(value) <= 1e-9 for value in diffs),
                                          losses=sum(value > 1e-9 for value in diffs)))
    cells_path = out / "cell-summary.csv"
    write_csv(cells_path, cell_rows)
    contrasts_path = out / "paired-contrasts.csv"
    write_csv(contrasts_path, contrast_rows)

    verification = dict(input_sha256=sha(input_path), protocol_sha256=sha(protocol_path),
                        windows=len(dataset), policies=list(POLICIES),
                        policy_runs=len(metric_rows), all_jobs_completed=True,
                        gpu_lease_and_serial_link_checks=True,
                        candidate_budget_mismatches=sum(int(row["candidate_count_mismatches"])
                                                        for row in candidate_rows),
                        windows_sha256=sha(windows_path),
                        candidate_audit_sha256=sha(candidate_path),
                        cell_summary_sha256=sha(cells_path),
                        paired_contrasts_sha256=sha(contrasts_path))
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")


if __name__ == "__main__":
    main()
