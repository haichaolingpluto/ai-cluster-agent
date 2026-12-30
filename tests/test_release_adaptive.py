"""Checks for budget limits, observation boundaries and cache invalidation."""
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ai_cluster_agent.release_adaptive import Adaptive, RULES, controller, estimate
from ai_cluster_agent.release_budget import Projection, candidates, P
from ai_cluster_agent.release_search import Job


def job(i, cards, arrival=0., size=80000):
    return Job(str(i), arrival, cards, 2., 6., size, 3., 5.)


def states(n, blocks):
    return {i:dict(phase="ready" if i < 2 else "queued",remaining=blocks*P["chunk_bytes"])
            for i in range(n)}


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = tempfile.TemporaryDirectory()
        cls.addClassCleanup(d.cleanup)
        path = Path(d.name)/"native.so"
        subprocess.run(["g++","-std=c++17","-O3","-ffp-contract=off","-fPIC","-shared",
                        "src/ai_cluster_agent/release_projection.cpp","-o",str(path)],check=True)
        cls.project = Projection(path)

    def test_cost_monotone_in_n_blocks_and_calibration(self):
        def get(n,b,k=21):
            return estimate(states(n,b), P["chunk_bytes"], k, RULES["adaptive"])
        self.assertGreater(get(10,6)[-1],get(48,6)[-1])
        self.assertGreater(get(32,2)[-1],get(32,12)[-1])
        self.assertGreater(get(30,7,10)[-1],get(30,7,50)[-1])
        self.assertEqual(get(32,9)[-1],4)

    def test_rounding_and_inert_states(self):
        s = states(2,1)
        s[2] = dict(phase="done", remaining=9999999)
        s[3] = dict(phase="post", remaining=0)
        s[4] = dict(phase="compute", remaining=P["chunk_bytes"]+1)
        n, blocks, computes, ns, cap = estimate(s,P["chunk_bytes"],21,RULES["adaptive"])
        self.assertEqual((n,blocks,computes,ns,cap),(4,4,1,76,5))

    def test_forced_actions_do_not_consume_a_budget(self):
        for v in ("rscs_adaptive","plain_adaptive"):
            engine = Adaptive([job(0,(0,1))],8,v,self.project,21)
            self.assertTrue(all(b is None for b in engine.run()["budgets"]))
            engine = Adaptive([job(0,(0,1)),job(1,(2,3))],8,v,self.project,21)
            engine.settle()
            engine.now = 2
            engine.settle()
            engine.now += P["max_wait"]
            engine.choose()
            self.assertEqual(engine.decisions[-1][2],"aged")
            self.assertIsNone(engine.budgets[-1])

    def test_changed_cap_with_same_owners_and_same_active_ids(self):
        js = [job(i,(2*i,2*i+1)) for i in range(4)]
        js += [job(4,(1,2)),job(5,(3,4)),job(6,(5,6))]
        for mode in ("plain","rscs"):
            e = Adaptive(js,8,mode+"_adaptive",self.project,21)
            e.settle()
            e.now = 2
            e.settle()
            for remaining, target in ((1,5),(800*P["chunk_bytes"],3),(10,5)):
                for s in e.states.values():
                    s["remaining"] = remaining
                actual = e.orders()
                self.assertEqual(e.cap,target)
                self.assertEqual(actual,candidates(e.snapshot(),mode,target))
                self.assertEqual(len(actual),target)

    def test_hidden_future_and_actual_post_do_not_change_first_budget(self):
        js = [job(0,(0,1)),job(1,(2,3)),job(2,(0,2))]
        changed = [replace(j,post_us=1000.) for j in js]+[job(3,(5,6),arrival=50.)]
        a,b = [Adaptive(jobs,8,"rscs_adaptive",self.project,21).run() for jobs in (js,changed)]
        self.assertEqual(a["budgets"][0],b["budgets"][0])
        self.assertEqual(a["decisions"][0],b["decisions"][0])
        self.assertNotEqual(a["jobs"],b["jobs"])

    def test_constant_cap_matches_fixed_trajectory(self):
        js = [job(0,(0,1)),job(1,(2,3)),job(2,(0,2)),job(3,(3,4),arrival=8.)]
        for mode in ("plain","rscs"):
            for value in (3,4,5,13):
                e = Adaptive(js,8,mode+"_adaptive",self.project,21)
                e.rule = (100,value,value)
                result = e.run()
                fixed = controller(js,8,f"{mode}_{value}",self.project,21).run()
                for k in ("events","jobs","metrics","decisions"):
                    self.assertEqual(result[k],fixed[k])

    def test_guardrails(self):
        for variant,k in (("rscs_adaptive",0),("plain_adaptive",-1),("rscs_future",21)):
            with self.assertRaises(ValueError):
                controller([job(0,(0,1))],8,variant,self.project,k)
