import unittest
from ai_cluster_agent.concurrent_scheduler import ConcurrentCommunicationScheduler
from ai_cluster_agent.synthetic_scheduler import SyntheticJob

class RaccsSchedulerTests(unittest.TestCase):
    def test_raccs_uses_wait_age_and_explicit_cost(self):
        jobs = [SyntheticJob("long", 0, 1, 10, 10), SyntheticJob("short", 0, 1, 1, 100)]
        result = ConcurrentCommunicationScheduler(1, policy="raccs", bandwidth_bytes_per_ps=10, latency_ps=1, raccs_weights={"duration": 1.0, "communication": 1.0, "age": 0.0, "gpu": 0.0}).run(jobs)
        self.assertEqual([j["job_id"] for j in result["jobs"]], ["long", "short"])

if __name__ == "__main__":
    unittest.main()
