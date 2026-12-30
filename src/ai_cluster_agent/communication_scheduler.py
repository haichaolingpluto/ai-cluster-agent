"""Compose the explicit communication model with synthetic queue baselines."""
from dataclasses import replace
from .communication_model import allreduce_time_ps
from .synthetic_scheduler import WaitingQueueScheduler


class CommunicationAwareScheduler:
    def __init__(self, gpu_capacity, policy="fcfs", *, bandwidth_bytes_per_ps=1,
                 latency_ps=0, alpha=0.0):
        self.queue = WaitingQueueScheduler(gpu_capacity, policy)
        self.bandwidth = bandwidth_bytes_per_ps
        self.latency = latency_ps
        self.alpha = alpha

    def run(self, jobs, contenders_by_job=None):
        contenders_by_job = contenders_by_job or {}
        adjusted = []
        compute_durations = {}
        communication = {}
        for job in jobs:
            contenders = contenders_by_job.get(job.job_id, 1)
            cost = allreduce_time_ps(job.communication_bytes, self.bandwidth, self.latency,
                                     contenders, self.alpha) if job.communication_bytes else 0
            compute_durations[job.job_id] = job.duration_ps
            communication[job.job_id] = {"communication_ps": cost, "contenders": contenders,
                                         "bytes": job.communication_bytes,
                                         "byte_semantics": "input_bytes_per_rank"}
            adjusted.append(replace(job, duration_ps=job.duration_ps + cost))
        result = self.queue.run(adjusted)
        for item in result["jobs"]:
            item["compute_ps"] = compute_durations[item["job_id"]]
            item.update(communication[item["job_id"]])
            item["total_duration_ps"] = item["finish_ps"] - item["start_ps"]
        result["communication_model"] = {"bandwidth_bytes_per_ps": self.bandwidth,
                                          "latency_ps": self.latency, "alpha": self.alpha}
        result["boundary"] = "explicit synthetic compute plus communication contention; no hardware timing"
        return result
