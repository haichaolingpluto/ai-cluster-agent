#!/usr/bin/env python3
"""Run reproducible CPU/synthetic policy comparisons from Alibaba job/task tables."""
import argparse, csv, hashlib, json
from pathlib import Path
from ai_cluster_agent.concurrent_scheduler import ConcurrentCommunicationScheduler
from ai_cluster_agent.synthetic_scheduler import SyntheticJob

JOB_COLUMNS = ["job_name", "inst_id", "user", "status", "start_time", "end_time"]
TASK_COLUMNS = ["job_name", "task_name", "inst_num", "status", "start_time", "end_time", "plan_cpu", "plan_mem", "plan_gpu", "gpu_type"]

def load_jobs(root, limit):
    jobs = {}
    with (root / "pai_job_table.csv").open(newline="") as f:
        for row in csv.reader(f):
            if len(row) != len(JOB_COLUMNS):
                continue
            value = dict(zip(JOB_COLUMNS, row))
            try:
                arrival = int(float(value["start_time"]))
            except ValueError:
                continue
            jobs[value["job_name"]] = {"arrival": arrival, "tasks": []}
    with (root / "pai_task_table.csv").open(newline="") as f:
        for row in csv.reader(f):
            if len(row) != len(TASK_COLUMNS):
                continue
            value = dict(zip(TASK_COLUMNS, row))
            if value["job_name"] not in jobs:
                continue
            try:
                instances = int(float(value["inst_num"]))
                gpu_each = float(value["plan_gpu"]) / 100.0
                if instances < 1 or gpu_each <= 0 or gpu_each != int(gpu_each):
                    continue
            except ValueError:
                continue
            jobs[value["job_name"]]["tasks"].append((instances, int(gpu_each)))
    result = []
    for job_id, value in jobs.items():
        total_gpu = sum(instances * gpu_each for instances, gpu_each in value["tasks"])
        if total_gpu <= 0 or total_gpu > 32:
            continue
        digest = hashlib.sha256(job_id.encode()).digest()
        compute = 20 + int.from_bytes(digest[:2], "big") % 81
        message = total_gpu * (1024 + int.from_bytes(digest[2:4], "big") % 16384)
        result.append(SyntheticJob(job_id, value["arrival"], total_gpu, compute, message))
    result.sort(key=lambda job: (job.arrival_ps, job.job_id))
    return result[:limit]

def summarize(result):
    jobs = result["jobs"]
    waits = [job["waiting_ps"] for job in jobs]
    comm = [job["communication_ps"] for job in jobs]
    return {"completed": len(jobs), "makespan_ps": result["makespan_ps"],
            "mean_waiting_ps": sum(waits) / len(waits), "p95_waiting_ps": sorted(waits)[max(0, int(len(waits) * .95) - 1)],
            "mean_communication_ps": sum(comm) / len(comm), "max_waiting_ps": max(waits),
            "large_job_waiting_ps": max((job["waiting_ps"] for job in jobs if job["gpu_request"] >= 8), default=0)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/cluster-trace-gpu-v2020")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--gpu-capacity", type=int, default=32)
    args = parser.parse_args()
    jobs = [job for job in load_jobs(Path(args.data), args.limit) if job.gpu_request <= args.gpu_capacity]
    policies = {}
    for policy in ["fcfs", "sjf", "contention_aware", "release_aware"]:
        scheduler = ConcurrentCommunicationScheduler(args.gpu_capacity, policy=policy,
            bandwidth_bytes_per_ps=32, latency_ps=10, alpha=0.5)
        policies[policy] = summarize(scheduler.run(jobs))
    output = {"schema_version": 1, "source": str(Path(args.data).resolve()),
              "source_semantics": "job/task resource and arrival structure; durations and communication are deterministic synthetic parameters from job id hash",
              "job_count": len(jobs), "gpu_capacity": args.gpu_capacity,
              "communication_model": {"bandwidth_bytes_per_ps": 32, "latency_ps": 10, "alpha": 0.5},
              "policies": policies,
              "boundary": "CPU/synthetic scheduling comparison; not real GPU or network timing"}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
