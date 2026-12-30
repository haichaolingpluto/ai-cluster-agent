import unittest
from ai_cluster_agent.communication_runtime import UnifiedEventBarrier, SyntheticAllReduceRuntime


class CommunicationRuntimeTests(unittest.TestCase):
    def test_barrier_requires_all_participants(self):
        barrier = UnifiedEventBarrier([0, 1])
        barrier.submit("p", 0, object())
        self.assertFalse(barrier.ready("p"))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            barrier.commit("p")

    def test_allreduce_has_unified_collective_time_and_causal_order(self):
        runtime = SyntheticAllReduceRuntime([0, 1], collective_latency_ps=7)
        result = runtime.run([({0: 3, 1: 5}, 848), ({0: 2, 1: 2}, 848)])
        self.assertEqual(result["rounds"][0]["collective_complete_ps"], 12)
        self.assertEqual(result["rounds"][1]["collective_complete_ps"], 21)
        events = result["events"]
        for iteration in range(2):
            compute = [e for e in events if e["kind"] == "compute" and e["phase"] == "complete" and e["id"].startswith(f"compute-{iteration}")]
            collective = [e for e in events if e["kind"] == "collective" and e["phase"] == "begin" and e["id"].startswith(f"allreduce-{iteration}")]
            self.assertEqual({e["time_ps"] for e in collective}, {max(e["time_ps"] for e in compute)})
            self.assertTrue(all(e["bytes"] == 848 for e in collective))

    def test_rejects_incomplete_rank_or_invalid_bytes(self):
        runtime = SyntheticAllReduceRuntime([0, 1])
        with self.assertRaisesRegex(ValueError, "cover"):
            runtime.run_round(0, {0: 1}, 848)
        with self.assertRaisesRegex(ValueError, "positive"):
            runtime.run_round(0, {0: 1, 1: 1}, 0)


if __name__ == "__main__":
    unittest.main()
