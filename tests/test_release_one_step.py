import copy
import json
import unittest
from dataclasses import replace

from ai_cluster_agent.release_search import Engine, Job
from ai_cluster_agent.release_diagnostics import offline_cost
from ai_cluster_agent.release_one_step import OneStepEngine, projected_engine, reference_action


class OneStepTests(unittest.TestCase):
    def jobs(self):
        return [Job("a", 0, (0, 1), 0, 4, 500, 0, 5),
                Job("b", 0, (2, 3), 0, 6, 100, 0, 7),
                Job("c", 0, (0, 1), 20, 8, 100, 22, 9),
                Job("future", 1000, (0, 1), 100, 10, 500, 90, 9)]

    def engine(self, **kwargs):
        e = OneStepEngine(self.jobs(), capacity=4, **kwargs)
        e.settle()
        return e

    def test_scores_match_independent_previous_offline_prediction(self):
        e = self.engine()
        for reference in ("shortest", "inherit"):
            for action in e.ready():
                expected = offline_cost(e, first=action, policy=reference)
                self.assertAlmostEqual(e.score(e.observation(), action, reference), expected)

    def test_only_one_chunk_forced_then_explicit_reference(self):
        e = self.engine(chunk_bytes=100)
        clone = projected_engine(e.observation(), reference="shortest", first_action="a",
            capacity=4, bandwidth=1024, chunk_bytes=100, latency=1, max_wait=100000,
            event_budget=200000, record=True)
        clone.execute()
        sends = [r["job"] for r in clone.events if r["event"] == "send"]
        self.assertEqual(sends[:2], ["a", "b"])

    def test_hidden_times_and_future_cannot_change_scores(self):
        e = self.engine()
        observed = copy.deepcopy(e.observation())
        expected = e.score(observed, "a", "inherit")
        e.jobs["a"] = replace(e.jobs["a"], compute_us=999, post_us=999)
        e.jobs["future"] = replace(e.jobs["future"], arrival_us=500, predicted_compute_us=999)
        e.states["a"]["end"] = 999
        self.assertEqual(e.observation(), observed)
        self.assertEqual(e.score(e.observation(), "a", "inherit"), expected)
        self.assertNotIn("future", observed["jobs"])

    def test_projection_retains_ready_age_and_estimated_residual(self):
        jobs = [Job("a", 0, (0, 1), 0, 1, 100, 0, 1),
                Job("b", 0, (2, 3), 50, 1, 100, 30, 1)]
        e = OneStepEngine(jobs, capacity=4)
        e.settle(); e.now = 10
        clone = projected_engine(e.observation(), reference="inherit", first_action="a",
            capacity=4, bandwidth=1024, chunk_bytes=100, latency=1, max_wait=100,
            event_budget=200000)
        self.assertEqual(clone.states["b"]["end"], 30)
        self.assertEqual(clone.states["a"]["ready"], 0)
        self.assertEqual(clone.pending, [])

    def test_guidance_only_order_same_scores_actions_and_events(self):
        for continuation in ("shortest", "inherit"):
            a = OneStepEngine(self.jobs(), capacity=4, continuation=continuation).run()
            b = OneStepEngine(self.jobs(), capacity=4, continuation=continuation, guidance="owner_order").run()
            self.assertEqual(a["events"], b["events"])
            self.assertEqual(a["jobs"], b["jobs"])
            for row in a["audit"]:
                if row["scores"]:
                    self.assertEqual(row["rollout_attempts"], 2*len(row["candidate_actions"]))
                    for ref, scores in row["scores"].items():
                        self.assertIn(row["reference_actions"][ref], {s["action"] for s in scores})

    def test_fixed_action_budget_exhaustion_returns_reference(self):
        e = self.engine(action_budget=1)
        expected = reference_action(e.observation(), "inherit", e.max_wait)
        self.assertEqual(e.choose(), expected)
        self.assertEqual(e.audit[-1]["fallback"], "ready_actions_exceed_fixed_budget")
        self.assertEqual(e.rollout_attempts, 0)

    def test_rollout_failure_returns_reference_and_jobs_complete(self):
        e = self.engine(rollout_event_budget=1)
        self.assertEqual(e.choose(), "a")
        self.assertEqual(e.audit[-1]["fallback"], "rollout_budget_or_no_progress")
        self.assertEqual(e.audit[-1]["rollout_attempts"], 4)
        self.assertEqual(e.run()["metrics"]["completed"], 4)

    def test_aging_override_shared_and_search_skipped(self):
        for continuation in ("shortest", "inherit"):
            e = self.engine(continuation=continuation, max_wait=1)
            e.now = 4; e.states["a"]["ready"] = 0; e.states["b"]["ready"] = 1
            self.assertEqual(e.choose(), "a")
            self.assertEqual(e.rollout_attempts, 0)
            self.assertEqual(e.audit[-1]["skip_reason"], "aging_override")

    def test_equal_cost_keeps_reference_not_candidate_enumeration_order(self):
        class Tied(OneStepEngine):
            def score(self, observed, action, reference):
                return 10.
        for guidance in ("unguided", "owner_order"):
            e = Tied(self.jobs(), capacity=4, continuation="inherit", guidance=guidance)
            e.settle()
            self.assertEqual(e.choose(), "a")
            self.assertEqual(e.audit[-1]["predicted_gain"], 0)

    def test_projection_rejects_future_or_unready_candidate(self):
        e = self.engine()
        args = dict(reference="inherit", first_action="a", capacity=4, bandwidth=1024,
                    chunk_bytes=100, latency=1, max_wait=100, event_budget=1000)
        obs = e.observation(); obs["jobs"]["c"]["arrival_us"] = 1
        with self.assertRaisesRegex(ValueError, "future"):
            projected_engine(obs, **args)
        args["first_action"] = "c"
        with self.assertRaisesRegex(ValueError, "not observed ready"):
            projected_engine(e.observation(), **args)

    def test_json_roundtrip_keeps_owner_reference_order_and_cost(self):
        e = self.engine(guidance="owner_order")
        observed = e.observation()
        restored = json.loads(json.dumps(observed))
        self.assertEqual(e.actions(observed), e.actions(restored))
        for ref in ("shortest", "inherit"):
            self.assertEqual(reference_action(observed, ref, e.max_wait),
                             reference_action(restored, ref, e.max_wait))
            self.assertEqual(e.score(observed, "a", ref), e.score(restored, "a", ref))

    def test_reference_matches_existing_policy_and_overrun_clamps(self):
        for ref in ("shortest", "inherit"):
            e = self.engine(continuation=ref, max_wait=1)
            self.assertEqual(reference_action(e.observation(), ref, e.max_wait), Engine.choose(e))
            e.now = 2
            self.assertEqual(reference_action(e.observation(), ref, e.max_wait), Engine.choose(e))
        jobs = [Job("a", 0, (0, 1), 0, 1, 100, 0, 1),
                Job("b", 0, (2, 3), 50, 1, 10, 5, 1)]
        e = OneStepEngine(jobs, capacity=4)
        e.settle(); e.now = 10
        clone = projected_engine(e.observation(), reference="shortest", first_action="a",
            capacity=4, bandwidth=1024, chunk_bytes=100, latency=1, max_wait=100,
            event_budget=200000, record=True)
        self.assertEqual(clone.states["b"]["end"], 10)
        clone.execute()
        self.assertEqual(next(r["job"] for r in clone.events if r["event"] == "send"), "a")
