"""Strict, offline job/task selection for synthetic release experiments.

All listed roles must be supported. This is a narrow all-integer-GPU cohort,
not a projection that silently drops CPU roles. Source completeness beyond the
two supplied tables cannot be established here. No historical finish times enter
the returned input records.
"""
import csv
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path


def number(raw, positive=False, integral=False):
    try:
        value = Decimal(raw)
    except (InvalidOperation, ValueError):
        raise ValueError("invalid number") from None
    if not value.is_finite() or value < 0 or (positive and value == 0):
        raise ValueError("invalid range")
    if integral and value != value.to_integral_value():
        raise ValueError("nonintegral request")
    return value


def load_complete_jobs(root, min_gpus=2, capacity=8):
    """Return every eligible job, sorted by exact arrival and ID, plus audit.

    Malformed rows attributable to a job invalidate that whole job. An empty
    identity makes completeness unknowable and prevents a frozen selection.
    Duplicate job IDs and duplicate role names are rejected, not merged.
    """
    if not 1 <= min_gpus <= capacity:
        raise ValueError("invalid GPU bounds")
    root = Path(root)
    jobs, invalid = {}, {}
    counts = Counter()
    with (root / "pai_job_table.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            counts["job_rows"] += 1
            if not row or not row[0]:
                raise ValueError("unattributable job row")
            job_id = row[0]
            if job_id in jobs or job_id in invalid:
                invalid[job_id] = "duplicate_job"
                continue
            try:
                if len(row) != 6:
                    raise ValueError()
                arrival = number(row[4])
            except ValueError:
                invalid[job_id] = "invalid_job_row"
                continue
            jobs[job_id] = {"job_id": job_id, "arrival_raw": str(arrival),
                            "roles": [], "total_gpus": 0}
    with (root / "pai_task_table.csv").open(newline="", encoding="utf-8") as f:
        for line, row in enumerate(csv.reader(f), 1):
            counts["task_rows"] += 1
            if not row or not row[0]:
                raise ValueError("unattributable task row")
            job_id = row[0]
            if job_id not in jobs:
                counts["orphan_task_rows"] += 1
                continue
            job = jobs[job_id]
            if len(row) != 10:
                invalid.setdefault(job_id, "malformed_task")
                continue
            try:
                instances = number(row[2], positive=True, integral=True)
                gpu = number(row[8]) / 100
                if gpu <= 0 or gpu != gpu.to_integral_value():
                    raise ValueError()
                number(row[6])
                number(row[7])
                if not row[1] or any(r["task_name"] == row[1] for r in job["roles"]):
                    raise ValueError()
            except ValueError:
                invalid.setdefault(job_id, "unsupported_or_invalid_role")
                counts["unsupported_or_invalid_task_rows"] += 1
                continue
            job["roles"].append({"task_name": row[1], "source_line": line,
                                 "inst_num_raw": row[2], "plan_gpu_raw": row[8],
                                 "plan_cpu_raw": row[6], "plan_mem_raw": row[7],
                                 "gpu_type_raw": row[9]})
            job["total_gpus"] += int(instances * gpu)
    eligible = []
    for job_id, job in jobs.items():
        reason = invalid.get(job_id)
        if reason is None:
            if not job["roles"]:
                reason = "no_task"
            elif not min_gpus <= job["total_gpus"] <= capacity:
                reason = "gpu_bounds"
        if reason:
            counts["rejected_" + reason] += 1
        else:
            eligible.append(job)
    counts["invalid_job_ids_without_valid_job_row"] = len(set(invalid) - jobs.keys())
    eligible.sort(key=lambda j: (Decimal(j["arrival_raw"]), j["job_id"]))
    counts["eligible_jobs"] = len(eligible)
    return eligible, dict(sorted(counts.items()))
