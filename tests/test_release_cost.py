"""Invariants for step 29 control, instrumentation and work reuse."""
import random
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ai_cluster_agent.release_budget import BUDGETS, Projection, candidates
from ai_cluster_agent.release_cost import MODES, Profile, TimedProjection, load_control
from ai_cluster_agent.release_cost_fast import Fast, STEPS
from ai_cluster_agent.release_search import Job


def job(i, cards, at=0, size=38000, compute=3):
    return Job(str(i), at, cards, compute, 5., size, 2.1, 4.)


class CostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        lib = Path(temp.name)/"projection.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC",
                        "src/ai_cluster_agent/release_projection.cpp", "-o", str(lib)], check=True)
        cls.projection, cls.timed = Projection(lib), TimedProjection(lib)
        cls.control = load_control().Pruned

    def setUp(self):
        self.jobs = [job("a", (0, 1)), job("b", (2, 3)), job("w", (0, 2)),
                     job("c", (4, 5), at=8), job("z", (3, 4), at=15)]

    def test_prefix_and_invalidation(self):
        e = Fast(self.jobs, 8, "rscs_5", self.projection, "reuse")
        e.settle()
        e.now = 3.
        e.settle()
        self.assertEqual(e.orders(), [(), ("a", "b"), ("b", "a")])
        e.orders()
        self.assertEqual(e.hits, 1)
        e.now = 15.
        e.settle()
        self.assertEqual(e.orders(), candidates(e.snapshot(), "rscs", 5))
        self.assertEqual(e.hits, 1)
        e.owners.pop(0)
        self.assertEqual(e.orders(), candidates(e.snapshot(), "rscs", 5))
        self.assertEqual(e.hits, 1)

    def test_active_domain_change_without_lease_change(self):
        js = [job(i, (i*2, i*2+1)) for i in range(3)] + [
              job(3,(0,2)), job(4,(2,4)), job(5,(0,4))]
        for mode in MODES:
            e = Fast(js, 8, mode+"_13", self.projection, "reuse")
            e.settle()
            e.now = 3.
            e.settle()
            self.assertGreater(len(e.orders()), 5)
            e.states["2"].update(phase="post", remaining=0)
            self.assertEqual(e.orders(), candidates(e.snapshot(), mode, 13))
            self.assertEqual(len(e.orders()), 5)

    def test_no_snapshot_before_pruning(self):
        def forbidden():
            self.fail("snapshot on pruned decision")
        js = [job("a",(0,1),size=100), job("b",(2,3)), job("w",(0,1))]
        for method in STEPS:
            e = Fast(js, 8, "rscs_5", self.projection, method)
            e.snapshot = forbidden
            self.assertEqual(e.run()["decisions"][0][2], "same")

    def test_no_future_or_actual_duration_in_first_choice(self):
        changed = [replace(j, post_us=999) for j in self.jobs[:3]] + [job("d",(2,4),at=12)]
        for mode in MODES:
            a, b = [Fast(js, 8, mode+"_5", self.projection, "packed").run()
                    for js in (self.jobs, changed)]
            self.assertEqual(a["decisions"][0], b["decisions"][0])
            self.assertNotEqual(a["jobs"], b["jobs"])

    def test_instrumentation_never_controls_other_trace(self):
        for driver in MODES:
            expected = self.control(self.jobs, 8, driver+"_5", self.projection).run()
            for mode in MODES:
                e = Profile(self.jobs, 8, mode+"_5", self.timed, self.control, driver)
                result = e.run()
                for key in ("jobs", "decisions", "events"):
                    self.assertEqual(result[key], expected[key])
                for sample, timing in zip(e.samples, e.times, strict=True):
                    self.assertEqual(sum(sample[7:]), timing[0])
                    self.assertGreaterEqual(min(sample[7:]), 0)

    def test_random_arrivals_all_budgets_and_scores(self):
        rng = random.Random(2901)
        for capacity in (8, 16, 32):
            js = self.jobs + [job(i, tuple(rng.sample(range(capacity), rng.randint(2,4))),
                                  rng.randrange(30), rng.randrange(500,18000),
                                  rng.randint(1,10)) for i in range(8)]
            for b in BUDGETS:
                for m in MODES:
                    args = (js, capacity, f"{m}_{b}", self.projection)
                    expected = self.control(*args).run()
                    for step in STEPS:
                        self.assertEqual(Fast(*args, step).run(), expected, (capacity, b, m, step))

    def test_unsupported_variants(self):
        with self.assertRaises(ValueError):
            Fast(self.jobs, 8, "guided_5", self.projection, "packed")
        with self.assertRaises(ValueError):
            Fast(self.jobs, 8, "rscs_5", self.projection, "oracle")
