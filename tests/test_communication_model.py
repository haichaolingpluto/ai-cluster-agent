import unittest
from ai_cluster_agent.communication_model import allreduce_time_ps, explain


class CommunicationModelTests(unittest.TestCase):
    def test_contention_increases_explicit_cost(self):
        alone = allreduce_time_ps(1000, 10, 5, contenders=1)
        shared = allreduce_time_ps(1000, 10, 5, contenders=2, alpha=0.5)
        self.assertEqual(alone, 105)
        self.assertEqual(shared, 255)
        self.assertGreater(shared, alone)

    def test_report_preserves_byte_semantics(self):
        report = explain(848, 1, 7, contenders=2, alpha=0.0)
        self.assertEqual(report["byte_semantics"], "input_bytes_per_rank")
        self.assertEqual(report["duration_ps"], 1703)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            allreduce_time_ps(0, 1, 1)
        with self.assertRaises(ValueError):
            allreduce_time_ps(1, 1, 1, contenders=0)


if __name__ == "__main__":
    unittest.main()
