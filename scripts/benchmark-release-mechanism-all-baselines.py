#!/usr/bin/env python3
"""Run all historical communication policies on the frozen step-32 inputs.

This is a follow-up comparison. It reuses the frozen mechanism-stress input
without regenerating or overwriting it, and writes all results to a new step-33
directory. The model is CPU/synthetic; no host wall time is used as simulated
GPU time.
"""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
from pathlib import Path

from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_search import Engine, Job


POLICIES = ("fifo", "shortest", "gpu_release", "inherit", "release_set", "search_all")
PARAMETERS = dict(capacity=16, bandwidth=4096.0, chunk_bytes=16384,
                  latency=0.5, max_wait=250.0, k=6, l=2, epsilon=0.0,
                  rollout_budget=13, rollout_event_budget=200000,
                  skip_forced=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
    # Engine accepts the same model parameters but not FairEngine's search-only
    # arguments. Keep the policy implementation otherwise identical.
    base = {key: value for key, value in PARAMETERS.items()
            if key not in {"rollout_budget", "rollout_event_budget", "skip_forced"}}
    return Engine(jobs, policy=policy, record=True, **base)


def metric_row(overlap, service, seed, policy, result):
    jcts = sorted(row["jct_us"] for row in result["jobs"])
    return dict(overlap=overlap, service=service, seed=seed, policy=policy,
                mean_jct_us=result["metrics"]["mean_jct_us"],
                p95_jct_us=jcts[45],
                makespan_us=result["metrics"]["makespan_us"])


def write_csv(path, rows):
    if not rows:
        raise ValueError("cannot write empty CSV")
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path,
                        default=Path("runs/release-mechanism-step32/input/windows.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    args.output.mkdir(parents=True)
    results_dir = args.output / "results"
    results_dir.mkdir()

    dataset = json.loads(args.input.read_text())
    if len(dataset) != 80 or any(len(item["jobs"]) != 48 for item in dataset):
        raise AssertionError("unexpected frozen input shape")
    rows = []
    for index, entry in enumerate(dataset):
        jobs = [job_from_dict(row) for row in entry["jobs"]]
        for policy in POLICIES:
            result = make_engine(jobs, policy).run()
            validate_trajectory(result)
            rows.append(metric_row(entry["overlap"], entry["service"], entry["seed"],
                                   policy, result))
            payload = dict(overlap=entry["overlap"], service=entry["service"],
                           seed=entry["seed"], policy=policy, result=result)
            name = f"{entry['overlap']}-{entry['service']}-{entry['seed']:02}-{policy}.json.gz"
            with gzip.GzipFile(results_dir / name, "xb", compresslevel=1, mtime=0) as stream:
                stream.write(json.dumps(payload, separators=(",", ":"),
                                       allow_nan=False).encode())
        print(f"{index + 1}/{len(dataset)}", flush=True)

    window_path = args.output / "windows.csv"
    write_csv(window_path, rows)

    cells = sorted({(r["overlap"], r["service"]) for r in rows})
    cell_rows = []
    for overlap, service in cells:
        for policy in POLICIES:
            block = [r for r in rows if r["overlap"] == overlap and
                     r["service"] == service and r["policy"] == policy]
            cell_rows.append(dict(overlap=overlap, service=service, policy=policy,
                                  windows=len(block),
                                  mean_jct_us=statistics.mean(r["mean_jct_us"] for r in block),
                                  mean_p95_jct_us=statistics.mean(r["p95_jct_us"] for r in block),
                                  mean_makespan_us=statistics.mean(r["makespan_us"] for r in block)))
    cell_path = args.output / "cell-summary.csv"
    write_csv(cell_path, cell_rows)

    references = [p for p in POLICIES if p != "release_set"]
    contrast_rows = []
    for overlap, service in cells:
        for reference in references:
            for metric in ("mean_jct_us", "p95_jct_us", "makespan_us"):
                guided = {(r["seed"]): r[metric] for r in rows
                          if r["overlap"] == overlap and r["service"] == service and
                          r["policy"] == "release_set"}
                baseline = {(r["seed"]): r[metric] for r in rows
                            if r["overlap"] == overlap and r["service"] == service and
                            r["policy"] == reference}
                values = [guided[s] - baseline[s] for s in sorted(guided)]
                contrast_rows.append(dict(overlap=overlap, service=service,
                                          reference=reference, metric=metric,
                                          windows=len(values), delta_mean=statistics.mean(values),
                                          wins=sum(v < -1e-9 for v in values),
                                          ties=sum(abs(v) <= 1e-9 for v in values),
                                          losses=sum(v > 1e-9 for v in values)))
    contrast_path = args.output / "contrasts-release-set.csv"
    write_csv(contrast_path, contrast_rows)

    protocol = dict(step=33, source_input=str(args.input), input_sha256=sha(args.input),
                    policies=list(POLICIES), parameters=PARAMETERS,
                    model_boundary="CPU/synthetic event model; frozen step-32 virtual GPU inputs; no hardware timing.")
    protocol_path = args.output / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    verification = dict(input_sha256=sha(args.input), protocol_sha256=sha(protocol_path),
                        windows=len(dataset), policy_runs=len(rows), completed=True,
                        gpu_lease_and_link_checks=True, windows_sha256=sha(window_path),
                        cell_summary_sha256=sha(cell_path), contrasts_sha256=sha(contrast_path))
    (args.output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")


if __name__ == "__main__":
    main()
