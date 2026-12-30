import unittest
from ai_cluster_agent.synthetic_scheduler import SyntheticJob, WaitingQueueScheduler


class SyntheticSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.jobs = [SyntheticJob("long", 0, 2, 10), SyntheticJob("short", 0, 1, 2)]

    def test_fcfs_preserves_arrival_order_and_releases_gpu(self):
        result = WaitingQueueScheduler(2, "fcfs").run(self.jobs)
        self.assertEqual([j["job_id"] for j in result["jobs"]], ["long", "short"])
        self.assertEqual(result["makespan_ps"], 12)
        self.assertEqual(result["jobs"][1]["waiting_ps"], 10)

    def test_sjf_changes_order_without_exceeding_capacity(self):
        result = WaitingQueueScheduler(2, "sjf").run(self.jobs)
        self.assertEqual([j["job_id"] for j in result["jobs"]], ["short", "long"])
        self.assertEqual(result["makespan_ps"], 12)
        starts = [e for e in result["events"] if e["event"] == "start"]
        self.assertTrue(all(e["gpu_request"] <= 2 for e in starts))

    def test_rejects_over_capacity_job(self):
        with self.assertRaisesRegex(ValueError, "capacity"):
            WaitingQueueScheduler(2).run([SyntheticJob("bad", 0, 3, 1)])


if __name__ == "__main__":
    unittest.main()
