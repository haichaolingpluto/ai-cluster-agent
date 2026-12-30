import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_search import Job


class FairReleaseTests(unittest.TestCase):
    def jobs(self):
        return [Job("a", 0, (0, 1), 0, 3, 500, 0, 3),
                Job("b", 0, (2, 3), 0, 2, 100, 0, 2),
                Job("c", 0, (0, 1, 2, 3), 2, 2, 100, 2, 2)]

    def test_both_pools_have_equal_distinct_actual_evaluations(self):
        for policy in ("release_set", "search_all"):
            result = FairEngine(self.jobs(), capacity=4, policy=policy, k=6, l=2).run()
            searched = [r for r in result["audit"] if r["pools"]]
            self.assertTrue(searched)
            for row in searched:
                a, b = row["pools"].values()
                self.assertEqual(a["attempts"], b["attempts"])
                for pool in (a, b):
                    self.assertEqual(len({tuple(s["order"]) for s in pool["scores"]}), pool["attempts"])
                    self.assertTrue(all(s["cost"] is not None for s in pool["scores"]))
            self.assertGreater(result["metrics"]["rollout_events"], 0)

    def test_one_rollout_budget_is_base_only(self):
        for policy in ("release_set", "search_all", "shortest"):
            result = FairEngine(self.jobs(), capacity=4, policy=policy, rollout_budget=1).run()
            if policy == "shortest":
                expected = result["jobs"]
            else:
                self.assertEqual(result["metrics"]["rollout_attempts"], 0)
                self.assertGreater(result["metrics"]["skipped_search_decisions"], 0)
                if policy == "release_set":
                    actual = result["jobs"]
        self.assertEqual(actual, expected)

    def test_skipping_forced_actions_preserves_complete_event_trace(self):
        for policy in ("release_set", "search_all"):
            old = FairEngine(self.jobs(), capacity=4, policy=policy, skip_forced=False).run()
            new = FairEngine(self.jobs(), capacity=4, policy=policy, skip_forced=True).run()
            self.assertEqual(new["events"], old["events"])
            self.assertEqual(new["jobs"], old["jobs"])
            self.assertLess(new["metrics"]["rollout_attempts"], old["metrics"]["rollout_attempts"])

    def test_all_policies_apply_same_aging_override(self):
        for policy in ("fifo", "shortest", "gpu_release", "inherit", "search_all", "release_set"):
            e = FairEngine(self.jobs(), capacity=4, policy=policy, max_wait=1)
            e.settle()
            e.now = 3
            e.states["a"]["ready"] = 0
            e.states["b"]["ready"] = 1
            self.assertEqual(e.choose(), "a")
            self.assertTrue(e.audit[-1]["aged"])
            self.assertEqual(e.rollout_attempts, 0)

    def test_budget_failure_retains_jobs_and_falls_back(self):
        e = FairEngine(self.jobs(), capacity=4, policy="release_set", rollout_event_budget=1)
        result = e.run()
        self.assertEqual(result["metrics"]["completed"], 3)
        self.assertGreater(result["metrics"]["fallback_decisions"], 0)
        baseline = FairEngine(self.jobs(), capacity=4, policy="shortest").run()
        self.assertEqual(result["jobs"], baseline["jobs"])

    def test_hidden_ledger_and_future_do_not_change_rollout(self):
        jobs = [replace(j, compute_us=10, predicted_compute_us=10) for j in self.jobs()]
        jobs += [Job("future", 1000, (0, 1), 900, 900, 900, 900, 900)]
        e = FairEngine(jobs, capacity=4, policy="release_set")
        e.settle()
        observed, score = e.snapshot(), e.rollout(())
        e.jobs["a"] = replace(e.jobs["a"], compute_us=999, post_us=999)
        e.states["a"]["end"] = 999
        e.jobs["future"] = replace(e.jobs["future"], arrival_us=500)
        self.assertEqual(e.snapshot(), observed)
        self.assertEqual(e.rollout(()), score)

    def test_real_release_follows_receive_and_post(self):
        job = Job("a", 0, (0, 1), 1, 7, 100, 1, 7)
        result = FairEngine([job], capacity=2, policy="release_set").run()
        receive = max(r["time_us"] for r in result["events"] if r["event"] == "receive")
        release = next(r["time_us"] for r in result["events"] if r["event"] == "release")
        self.assertEqual(release, receive+7)

    def test_loader_reads_development_without_other_split_files(self):
        spec = importlib.util.spec_from_file_location("fair_bench", "scripts/benchmark-release-fair.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"job_id": str(i)} for i in range(96)]
            path = root/"development.json"
            path.write_text(json.dumps(rows))
            (root/"audit.json").write_text(json.dumps({"splits": {"development": {
                "sha256": mod.sha(path), "windows": [[str(i) for i in range(96)]]}}}))
            self.assertEqual(mod.load_development(root)[0], rows)
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                mod.load_development(root)
