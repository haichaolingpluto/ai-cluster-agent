"""Deterministic CPU/synthetic waiting-queue baselines.

This is an experiment model, not a GPU or network simulator. Durations and
communication costs are explicit synthetic inputs.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SyntheticJob:
    job_id: str
    arrival_ps: int
    gpu_request: int
    duration_ps: int
    communication_bytes: int = 0


class WaitingQueueScheduler:
    def __init__(self, gpu_capacity, policy="fcfs"):
        if not isinstance(gpu_capacity, int) or gpu_capacity <= 0:
            raise ValueError("gpu capacity must be positive")
        if policy not in {"fcfs", "sjf"}:
            raise ValueError("unsupported policy")
        self.gpu_capacity = gpu_capacity
        self.policy = policy

    def run(self, jobs):
        jobs = list(jobs)
        if not jobs or len({j.job_id for j in jobs}) != len(jobs):
            raise ValueError("jobs must be nonempty with unique IDs")
        if any(j.arrival_ps < 0 or j.gpu_request <= 0 or j.duration_ps <= 0 for j in jobs):
            raise ValueError("job fields must be positive")
        if any(j.gpu_request > self.gpu_capacity for j in jobs):
            raise ValueError("job exceeds GPU capacity")
        pending = sorted(jobs, key=lambda j: (j.arrival_ps, j.job_id))
        waiting = []
        active = None
        free = self.gpu_capacity
        now = 0
        events = []
        completed = []

        def admit_ready(until):
            while pending and pending[0].arrival_ps <= until:
                job = pending.pop(0)
                waiting.append(job)
                events.append({"time_ps": job.arrival_ps, "event": "arrive", "job_id": job.job_id})

        while pending or waiting or active:
            if active is None:
                next_arrival = pending[0].arrival_ps if pending else None
                if not waiting and next_arrival is not None and next_arrival > now:
                    now = next_arrival
                admit_ready(now)
                if waiting:
                    if self.policy == "sjf":
                        waiting.sort(key=lambda j: (j.duration_ps, j.arrival_ps, j.job_id))
                    else:
                        waiting.sort(key=lambda j: (j.arrival_ps, j.job_id))
                    chosen = next((j for j in waiting if j.gpu_request <= free), None)
                    if chosen is not None:
                        waiting.remove(chosen)
                        free -= chosen.gpu_request
                        active = (chosen, now + chosen.duration_ps)
                        events.append({"time_ps": now, "event": "start", "job_id": chosen.job_id,
                                       "gpu_request": chosen.gpu_request, "communication_bytes": chosen.communication_bytes})
                        continue
                    if next_arrival is not None and next_arrival > now:
                        now = next_arrival
                        admit_ready(now)
                        continue
                    raise RuntimeError("queue made no progress")
            if active is not None:
                job, finish = active
                now = finish
                free += job.gpu_request
                completed.append({"job_id": job.job_id, "arrival_ps": job.arrival_ps,
                                  "start_ps": finish - job.duration_ps, "finish_ps": finish,
                                  "waiting_ps": finish - job.duration_ps - job.arrival_ps,
                                  "gpu_request": job.gpu_request})
                events.append({"time_ps": finish, "event": "complete", "job_id": job.job_id})
                active = None
                admit_ready(now)
        return {"policy": self.policy, "gpu_capacity": self.gpu_capacity,
                "jobs": completed, "events": events,
                "makespan_ps": max(j["finish_ps"] for j in completed),
                "boundary": "explicit synthetic durations; no GPU or network wall-clock inference"}
