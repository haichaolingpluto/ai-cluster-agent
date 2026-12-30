import unittest
from dataclasses import replace

from ai_cluster_agent.release_search import Engine, Job


class ReleaseSearchTests(unittest.TestCase):
    def test_rollout_ignores_hidden_durations_and_future_jobs(self):
        jobs = [Job("owner", 0, (0, 1), 100, 20, 100, 80, 10),
                Job("wait", 0, (0, 1), 20, 5, 100, 30, 5),
                Job("future", 1000, (0, 1), 20, 5, 100, 30, 5)]
        engine = Engine(jobs, capacity=2, policy="release_set")
        engine.settle()
        before = engine.rollout(())
        snapshot = engine.snapshot()
        # Keep the same observed snapshot; perturb the simulator's hidden ledger.
        engine.jobs["owner"] = replace(jobs[0], compute_us=900, post_us=700)
        engine.states["owner"]["end"] = 900
        engine.jobs["future"] = replace(jobs[2], arrival_us=500, compute_us=900)
        self.assertEqual(engine.snapshot(), snapshot)
        self.assertEqual(engine.rollout(()), before)

    def test_payload_and_nonpreemptive_release(self):
        job = Job("a", 0, (0, 1), 3, 2, 100, 3, 2)
        self.assertEqual(job.payload_bytes, 200)
        result = Engine([job], capacity=2, bandwidth=100, chunk_bytes=100,
                        latency=1, policy="release_set").run()
        events = result["events"]
        release = next(e for e in events if e["event"] == "release")
        self.assertGreaterEqual(release["time_us"], 3 + 2)
        self.assertEqual(result["metrics"]["completed"], 1)

    def test_waiting_job_owner_appears_in_release_candidates(self):
        jobs = [
            Job("owner", 0, (0, 1), 0, 0, 500, 0, 0),
            Job("other", 0, (2, 3), 0, 0, 50, 0, 0),
            Job("waiting", 0, (0, 1), 0, 0, 10, 0, 0),
        ]
        result = Engine(jobs, capacity=4, bandwidth=100, chunk_bytes=100,
                        latency=1, policy="release_set", k=4, l=2).run()
        self.assertGreater(result["metrics"]["candidate_evaluations"], 0)
        first_send = next(e["job"] for e in result["events"] if e["event"] == "send")
        self.assertEqual(first_send, "other")
        self.assertTrue(any(e["event"] == "admit" and e["job"] == "waiting"
                            for e in result["events"]))

    def test_future_arrival_is_not_in_policy_snapshot(self):
        jobs = [
            Job("early", 0, (0, 1), 0, 0, 100, 0, 0),
            Job("late", 100, (2, 3), 0, 0, 100, 0, 0),
        ]
        result = Engine(jobs, capacity=4, bandwidth=100, chunk_bytes=100,
                        latency=1, policy="release_set").run()
        early = [d for d in result["decisions"] if d["snapshot"]["time_us"] < 100]
        self.assertTrue(early)
        self.assertTrue(all("late" not in d["snapshot"]["jobs"] for d in early))


if __name__ == "__main__":
    unittest.main()
