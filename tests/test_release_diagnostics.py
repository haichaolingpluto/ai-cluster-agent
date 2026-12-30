import copy
import unittest
from dataclasses import asdict, replace
from ai_cluster_agent.release_search import Job
from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_diagnostics import (DiagnosticEngine, offline_clone, offline_cost,
                                                 opportunity, prediction_variant, diagnose_choice,
                                                 offline_replan_cost)


class ReleaseDiagnosticTests(unittest.TestCase):
    def jobs(self):
        return [Job("a", 0, (0, 1), 0, 4, 100, 0, 5),
                Job("b", 0, (2, 3), 0, 6, 300, 0, 7),
                Job("c", 0, (0, 1, 2, 3), 20, 8, 100, 22, 9),
                Job("future", 1000, (0, 1), 100, 10, 500, 90, 9)]

    def test_variants_only_change_predictions(self):
        for name in ("original", "half_error", "double_error", "constant_compute", "constant_post", "constant_both"):
            for a,b in zip(self.jobs(), prediction_variant(self.jobs(), name)):
                da,db = asdict(a),asdict(b)
                for field in ("predicted_compute_us", "predicted_post_us"):
                    da.pop(field); db.pop(field)
                self.assertEqual(da,db)
                if name == "constant_compute":
                    self.assertEqual(a.predicted_post_us, b.predicted_post_us)
                if name == "constant_post":
                    self.assertEqual(a.predicted_compute_us, b.predicted_compute_us)

    def test_offline_true_ledger_separated_from_policy(self):
        e = FairEngine(self.jobs(), capacity=4, policy="release_set")
        e.settle()
        predicted, truth = offline_cost(e), offline_cost(e, truth=True)
        e.jobs["a"] = replace(e.jobs["a"], post_us=900)
        self.assertEqual(offline_cost(e), predicted)
        self.assertNotEqual(offline_cost(e, truth=True), truth)

    def test_offline_excludes_future_even_with_true_durations(self):
        e = FairEngine(self.jobs(), capacity=4)
        e.settle()
        for truth in (False, True):
            clone = offline_clone(e, truth=truth)
            self.assertNotIn("future", clone.jobs)
            self.assertEqual(clone.pending, [])

    def test_offline_diagnostics_do_not_mutate_policy_state(self):
        e = FairEngine(self.jobs(), capacity=4, policy="release_set")
        e.settle()
        before = copy.deepcopy(e.__dict__)
        row = diagnose_choice(e, e.preferred())
        self.assertEqual(e.__dict__, before)
        self.assertTrue(row["scores"])

    def test_instrumentation_preserves_all_actual_events(self):
        kwargs = dict(capacity=4, policy="release_set")
        plain = FairEngine(self.jobs(), **kwargs).run()
        diagnostic = DiagnosticEngine(self.jobs(), **kwargs)
        measured = diagnostic.run()
        self.assertEqual(plain["events"], measured["events"])
        self.assertEqual(plain["jobs"], measured["jobs"])
        self.assertTrue(diagnostic.offline_diagnostics)

    def test_offline_predicted_cost_matches_policy_rollout(self):
        e = FairEngine(self.jobs(), capacity=4, policy="release_set")
        e.settle()
        for order in ((), ("a",), ("b", "a")):
            self.assertEqual(e.rollout(order), offline_cost(e, order=order))

    def test_multi_owner_count_accepts_json_owner_keys(self):
        e = FairEngine(self.jobs(), capacity=4)
        e.settle()
        snap = e.snapshot()
        snap["owners"] = {str(k): v for k,v in snap["owners"].items()}
        info = opportunity(snap)
        self.assertEqual(info["ready_count"], 2)
        self.assertTrue(info["has_multi_ready_owner"])
        self.assertEqual(info["groups"][0]["owners"], ["a", "b"])

    def test_forced_first_is_exactly_one_chunk_then_baseline(self):
        e = FairEngine(self.jobs(), capacity=4, chunk_bytes=100)
        e.settle()
        clone = offline_clone(e, truth=True, first="b")
        clone.record = True
        clone.execute()
        sends = [r["job"] for r in clone.events if r["event"] == "send"]
        self.assertEqual(sends[:2], ["b", "a"])

    def test_replan_chosen_action_reproduces_actual_arrived_job_cost(self):
        jobs = self.jobs()[:-1]
        e = FairEngine(jobs, capacity=4, policy="release_set")
        e.settle()
        chosen = e.choose()
        cost = offline_replan_cost(e, chosen)
        result = e.run()
        self.assertAlmostEqual(cost, sum(j["finish_us"] for j in result["jobs"]))
