import unittest
from ai_cluster_agent.communication_scheduler import CommunicationAwareScheduler
from ai_cluster_agent.synthetic_scheduler import SyntheticJob


class CommunicationSchedulerTests(unittest.TestCase):
    def test_communication_cost_is_included_and_reported(self):
        jobs = [SyntheticJob("a", 0, 1, 10, communication_bytes=100)]
        result = CommunicationAwareScheduler(1, bandwidth_bytes_per_ps=10, latency_ps=5).run(jobs)
        item = result["jobs"][0]
        self.assertEqual(item["compute_ps"], 10)
        self.assertEqual(item["communication_ps"], 15)
        self.assertEqual(item["total_duration_ps"], 25)
        self.assertEqual(result["makespan_ps"], 25)

    def test_contention_changes_total_duration_without_changing_bytes(self):
        jobs = [SyntheticJob("a", 0, 1, 1, communication_bytes=100)]
        result = CommunicationAwareScheduler(1, bandwidth_bytes_per_ps=10, latency_ps=5, alpha=0.5).run(jobs, {"a": 2})
        self.assertEqual(result["jobs"][0]["communication_ps"], 30)
        self.assertEqual(result["jobs"][0]["bytes"], 100)
        self.assertEqual(result["jobs"][0]["byte_semantics"], "input_bytes_per_rank")


if __name__ == "__main__":
    unittest.main()
