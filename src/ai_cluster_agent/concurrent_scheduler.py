"""Small concurrent synthetic scheduler for contention experiments."""
from .communication_model import allreduce_time_ps


class ConcurrentCommunicationScheduler:
    def __init__(self, gpu_capacity, policy="fcfs", *, bandwidth_bytes_per_ps=1,
                 latency_ps=0, alpha=0.0, raccs_weights=None):
        if gpu_capacity <= 0 or policy not in {"fcfs", "sjf", "contention_aware", "release_aware", "raccs"}:
            raise ValueError("invalid scheduler configuration")
        self.capacity = gpu_capacity
        self.policy = policy
        self.bandwidth = bandwidth_bytes_per_ps
        self.latency = latency_ps
        self.alpha = alpha
        self.raccs_weights = raccs_weights or {"duration": 1.0, "communication": 1.0, "age": 0.1, "gpu": 0.0}

    def run(self, jobs):
        jobs = sorted(jobs, key=lambda j: (j.arrival_ps, j.job_id))
        if not jobs or len({j.job_id for j in jobs}) != len(jobs):
            raise ValueError("jobs must be nonempty and unique")
        if any(j.gpu_request > self.capacity for j in jobs):
            raise ValueError("job exceeds GPU capacity")
        pending, waiting, active, completed, events = list(jobs), [], [], [], []
        now = 0
        free = self.capacity
        while pending or waiting or active:
            if not active and not waiting and pending:
                now = max(now, pending[0].arrival_ps)
            while pending and pending[0].arrival_ps <= now:
                job = pending.pop(0); waiting.append(job)
                events.append({"time_ps": job.arrival_ps, "event": "arrive", "job_id": job.job_id})
            if self.policy == "sjf":
                waiting.sort(key=lambda j: (j.duration_ps, j.arrival_ps, j.job_id))
            elif self.policy == "raccs":
                weights = self.raccs_weights
                def score(job):
                    contenders = len(active) + 1
                    comm = allreduce_time_ps(job.communication_bytes, self.bandwidth, self.latency, contenders, self.alpha) if job.communication_bytes else 0
                    age = max(0, now - job.arrival_ps)
                    return (weights.get("duration", 1.0) * job.duration_ps
                            + weights.get("communication", 1.0) * comm
                            - weights.get("age", 0.1) * age
                            + weights.get("gpu", 0.0) * job.gpu_request, job.arrival_ps, job.job_id)
                waiting.sort(key=score)
            else:
                waiting.sort(key=lambda j: (j.arrival_ps, j.job_id))
            started = True
            while started:
                started = False
                for job in list(waiting):
                    if self.policy == "contention_aware" and active and job.gpu_request * 2 >= self.capacity:
                        continue
                    if self.policy == "release_aware" and waiting:
                        largest = max(waiting, key=lambda item: (item.gpu_request, item.arrival_ps, item.job_id))
                        if largest.job_id != job.job_id and free - job.gpu_request < largest.gpu_request:
                            continue
                    if job.gpu_request <= free:
                        waiting.remove(job); free -= job.gpu_request
                        contenders = len(active) + 1
                        comm = allreduce_time_ps(job.communication_bytes, self.bandwidth, self.latency, contenders, self.alpha) if job.communication_bytes else 0
                        finish = now + job.duration_ps + comm
                        active.append((job, finish, comm, contenders))
                        events.append({"time_ps": now, "event": "start", "job_id": job.job_id, "contenders": contenders, "communication_ps": comm})
                        started = True
                        break
            if active:
                next_finish = min(item[1] for item in active)
                now = next_finish
                done = [item for item in active if item[1] == next_finish]
                active = [item for item in active if item[1] != next_finish]
                for job, finish, comm, contenders in done:
                    free += job.gpu_request
                    completed.append({"job_id": job.job_id, "arrival_ps": job.arrival_ps, "start_ps": finish - job.duration_ps - comm, "finish_ps": finish, "waiting_ps": finish - job.duration_ps - comm - job.arrival_ps, "compute_ps": job.duration_ps, "communication_ps": comm, "contenders": contenders, "gpu_request": job.gpu_request})
                    events.append({"time_ps": finish, "event": "complete", "job_id": job.job_id})
            elif pending:
                now = max(now, pending[0].arrival_ps)
        return {"policy": self.policy, "gpu_capacity": self.capacity, "jobs": completed, "events": events, "makespan_ps": max(j["finish_ps"] for j in completed), "boundary": "explicit concurrent synthetic contention; no hardware timing"}
