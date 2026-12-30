"""Development budget experiment contract and native projection equivalence."""
import random
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ai_cluster_agent.release_attribution import fixed_pools
from ai_cluster_agent.release_budget import (BUDGETS, BudgetEngine, Projection, candidates,
                                             remap)
from ai_cluster_agent.release_search import Engine, Job


def job(i, start, placement, size=10001, compute=2., post=9.):
    return Job(str(i), start, placement, compute, post, size, compute * 0.7, post * 0.5)


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        library = Path(temp.name)/"projection.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                        "-ffp-contract=off", "-shared", "-fPIC",
                        "src/ai_cluster_agent/release_projection.cpp", "-o", str(library)], check=True)
        cls.project = Projection(library)

    def test_inputs_preserve_each_profile(self):
        # Use the frozen preimage of one development ID without invoking the benchmark.
        j = job("43e5a8c1d7af19926a9b8519", 0, (2, 3))
        self.assertEqual(remap(j, 8), j)
        for c in (16, 32):
            new = remap(j, c)
            self.assertEqual(replace(new, placement=j.placement), j)
            self.assertEqual(tuple(g % 8 for g in new.placement), j.placement)
        with self.assertRaises(ValueError):
            remap(replace(j, placement=(1, 2)), 16)

    def test_reject_out_of_scope_projections(self):
        j = job(1, 0, (0, 1))
        for jobs in ([replace(j, predicted_post_us=0)], [replace(j, input_bytes_per_rank=0)],
                     [replace(j, id=str(i)) for i in range(49)]):
            with self.assertRaises(ValueError):
                BudgetEngine(jobs, 8, "plain_3", self.project)
        for v in ("plain_6", "skip_1", "oracle"):
            with self.assertRaises(ValueError):
                BudgetEngine([j], 8, v, self.project)

    def test_fixed_and_sparse_order_semantics(self):
        js = [job("a", 0, (0, 1)), job("c", 0, (2, 3)), job("b", 0, (4, 5)),
              job("x", 0, (1, 2)), job("y", 0, (3, 4))]
        engine = BudgetEngine(js, 8, "rscs_13", self.project)
        engine.settle()
        snap = engine.snapshot()
        self.assertEqual(candidates(snap, "rscs", 13),
                         [(), ("a", "c"), ("c", "a"), ("b", "c"), ("c", "b")])
        self.assertEqual(candidates(snap, "reverse", 2), [(), ("c",)])
        for b in BUDGETS:
            self.assertEqual(candidates(snap, "plain", b), fixed_pools(snap, b)["search_all"])
            self.assertEqual(candidates(snap, "guided", b), fixed_pools(snap, b)["release_set"])
            self.assertEqual(candidates(snap, "owners", b), fixed_pools(snap, b, True)["release_set"])
            self.assertEqual(candidates(snap, "rscs", b), candidates(snap, "skip", b))

    def test_aging_and_single_sender_are_free_of_forecasts(self):
        def forbidden(*args):
            self.fail("projection on forced action")
        a, b = job("a", 0, (0, 1)), job("b", 0, (2, 3))
        e = BudgetEngine([a], 8, "plain_13", forbidden)
        self.assertEqual(e.run()["metrics"]["candidate_evaluations"], 0)
        e = BudgetEngine([a, b], 8, "rscs_13", forbidden)
        e.settle()
        e.now = 2
        e.settle()
        e.now = 252
        self.assertEqual(e.choose(), "a")
        self.assertEqual(e.decisions[0][2], "aged")

    def test_skip_preserves_every_chunk(self):
        js = [job("a", 0, (0, 1), 8000), job("b", 0, (2, 3), 18000),
              job("x", 0, (0, 1))]
        first = BudgetEngine(js, 8, "rscs_3", self.project).run()
        second = BudgetEngine(js, 8, "skip_3", self.project).run()
        self.assertGreater(first["metrics"]["candidate_evaluations"], 0)
        self.assertEqual(second["metrics"]["candidate_evaluations"], 0)
        self.assertEqual(first["events"], second["events"])
        self.assertEqual(first["jobs"], second["jobs"])

    def test_first_observation_excludes_future_and_truth(self):
        js = [job("a", 0, (0, 1)), job("b", 0, (2, 3)), job("x", 0, (0, 1))]
        changed = [replace(j, post_us=500) for j in js] + [job("z", 30, (6, 7))]
        results = [BudgetEngine(group, 8, "plain_5", self.project, audit=True).run()
                   for group in (js, changed)]
        self.assertEqual(results[0]["audit"][0], results[1]["audit"][0])
        self.assertNotIn("z", results[1]["audit"][0]["snapshot"]["jobs"])
        self.assertNotEqual(results[0]["jobs"], results[1]["jobs"])

    def test_python_projection_equivalence(self):
        # Includes forecast overruns, overlapping leases, ties, queued jobs and
        # sparse arrivals. The reference uses the original Python event loop.
        rng = random.Random(2801)
        tests = []
        def compare(snap, since, orders):
            actual = self.project(snap, since, orders)
            self.assertEqual(actual, [Engine.rollout(engine, o) for o in orders])
            tests.append(len(orders))
            return actual
        for c in (8, 16, 32):
            js = [job("b", 0, (0, 1), 16005), job("z", 0, (c-2, c-1), 12009),
                  job("x", 0, (1, c-1)), job("q", 0, (2, 3), compute=2.5)]
            js += [job(str(k), rng.randrange(20), tuple(rng.sample(range(c), 2)),
                       rng.randrange(1000, 13000), rng.randrange(1, 11)) for k in range(6)]
            for variant in ("rscs_7", "plain_5"):
                engine = BudgetEngine(js, c, variant, compare)
                engine.run()
        self.assertGreater(sum(tests), 100)
