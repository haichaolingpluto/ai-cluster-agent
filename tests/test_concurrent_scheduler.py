import unittest
from ai_cluster_agent.concurrent_scheduler import ConcurrentCommunicationScheduler
from ai_cluster_agent.synthetic_scheduler import SyntheticJob


class ConcurrentSchedulerTests(unittest.TestCase):
    def test_jobs_share_capacity_and_record_contention(self):
        jobs = [SyntheticJob("a", 0, 1, 10, 100), SyntheticJob("b", 0, 1, 10, 100)]
        result = ConcurrentCommunicationScheduler(2, bandwidth_bytes_per_ps=10, latency_ps=5).run(jobs)
        self.assertEqual(result["makespan_ps"], 35)
        self.assertEqual(sorted(j["contenders"] for j in result["jobs"]), [1, 2])
        self.assertEqual(len([e for e in result["events"] if e["event"] == "start"]), 2)

    def test_contention_aware_waits_for_large_job_when_active(self):
        jobs = [SyntheticJob("small", 0, 1, 10, 100), SyntheticJob("large", 0, 1, 10, 100)]
        result = ConcurrentCommunicationScheduler(2, policy="contention_aware", bandwidth_bytes_per_ps=10, latency_ps=5).run(jobs)
        self.assertEqual([j["contenders"] for j in result["jobs"]], [1, 1])
        self.assertEqual(result["makespan_ps"], 50)

    def test_release_aware_reserves_capacity_for_larger_waiting_job(self):
        jobs = [SyntheticJob("running", 0, 2, 10, 0), SyntheticJob("small", 1, 1, 2, 0), SyntheticJob("large", 1, 2, 3, 0)]
        result = ConcurrentCommunicationScheduler(2, policy="release_aware").run(jobs)
        starts = [e["job_id"] for e in result["events"] if e["event"] == "start"]
        self.assertEqual(starts, ["running", "large", "small"])

    def test_capacity_forces_waiting(self):
        jobs = [SyntheticJob("a", 0, 2, 10, 0), SyntheticJob("b", 0, 1, 2, 0)]
        result = ConcurrentCommunicationScheduler(2).run(jobs)
        self.assertEqual(result["jobs"][1]["waiting_ps"], 10)


if __name__ == "__main__":
    unittest.main()
