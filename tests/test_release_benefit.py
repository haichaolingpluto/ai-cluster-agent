"""Tests of the step-31 search rule independent of the development traces."""
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ai_cluster_agent.release_benefit import PRIMARY, controller, potential, prefix
from ai_cluster_agent.release_budget import P, Projection
from ai_cluster_agent.release_guard import Guard
from ai_cluster_agent.release_search import Job


def jobs(two=True):
    # With equal predicted tails, the pair needs both transfers to finish.
    # A queue needing only sender b can benefit from serving b ahead of a.
    return [Job(i,0.,cards,2.,6.,80000,3.,5.) for i,cards in (
        ("a",(0,1)),("b",(2,3)),("q",(0,2) if two else (2,3)))]


class BenefitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        path = Path(temp.name)/"native.so"
        subprocess.run(["g++","-O3","-std=c++17","-ffp-contract=off","-fPIC","-shared",
                        "src/ai_cluster_agent/release_projection.cpp","-o",str(path)],check=True)
        cls.native = Projection(path)

    def engine(self, js, policy=PRIMARY):
        e = controller(js,8,policy,self.native,21)
        e.settle()
        e.now = 2.
        e.settle()
        return e

    def test_two_jobs_exchange_and_third_owner(self):
        self.assertEqual(potential(4,1,8,7,0,True),4)
        self.assertEqual(potential(4,7,8,1,0,True),0)
        self.assertEqual(potential(4,1,8,7,16,False),3)
        self.assertEqual(potential(4,1,8,7,20,False),0)

    def test_prefix_keeps_best_and_default(self):
        self.assertEqual(prefix(5,0,0,4.5),0)
        self.assertEqual(prefix(5,.01,1,4.5),2)
        self.assertEqual(prefix(5,.01,3,4.5),4)
        self.assertEqual(prefix(5,99.,1,4.5),5)
        self.assertEqual(prefix(3,4.5,1,4.5),3)

    def test_zero_gain_and_guard(self):
        e = self.engine(jobs())
        self.assertEqual(e.choose(),"a")
        self.assertEqual(e.decisions[-1][2:],("no_gain",(),()))
        self.assertIsNone(e.last_send)
        g = Guard(jobs(),8,self.native,21)
        g.settle()
        g.now = 2.
        g.settle()
        g.choose()
        _,_,reason,orders,costs = g.decisions[-1]
        self.assertEqual((reason,orders),("guard",[(),("a","b"),("b","a")]))
        self.assertEqual(costs,self.native(g.snapshot(),{"a":2.,"b":2.},orders))
        self.assertEqual(g.budgets[-1][-3:],(0.,0,3))

    def test_continue_only_once(self):
        e = self.engine(jobs(False))
        first = e.choose()
        self.assertEqual(e.decisions[-1][3],[(),("b",)])
        self.assertEqual(e.choose(),first)
        self.assertIsNone(e.budgets[-1])
        e.choose()
        self.assertEqual([x[2] for x in e.decisions],["scored","continue","scored"])

    def test_invalidate_on_default_change_or_arrival(self):
        e = self.engine(jobs(False))
        e.choose()
        e.states["b"]["remaining"] -= 1
        e.choose()
        self.assertEqual(e.decisions[-1][2],"same")
        js = jobs(False)
        e = self.engine(js+[replace(js[-1],id="r",arrival_us=3.)])
        e.choose()
        e.now = 3.
        e.settle()
        e.choose()
        self.assertEqual(e.decisions[-1][2],"scored")

    def test_aged_and_single_precede_budget(self):
        e = self.engine(jobs(False))
        e.choose()
        e.now += P["max_wait"]
        e.choose()
        self.assertEqual(e.decisions[-1][2],"aged")
        self.assertIsNone(e.budgets[-1])
        self.assertIsNone(e.last_send)
        self.assertTrue(all(v is None for v in controller(jobs()[:1],8,PRIMARY,self.native,21).run()["budgets"]))

    def test_no_future_arrival_or_true_durations_in_proxy(self):
        js = jobs(False)
        hidden = [replace(j,post_us=1000.) for j in js]+[replace(js[0],id="r",arrival_us=40.)]
        a,b = [controller(work,8,PRIMARY,self.native,21).run() for work in (js,hidden)]
        for k in ("decisions","budgets"):
            self.assertEqual(a[k][0],b[k][0])
        self.assertNotEqual(a["jobs"],b["jobs"])

    def test_unchanged_positive_decision_of_guard(self):
        js = jobs(False)
        regular = controller(js,8,PRIMARY,self.native,21).run()
        guarded = Guard(js,8,self.native,21).run()
        for k in ("budgets","decisions","events","jobs"):
            self.assertEqual(regular[k],guarded[k])
