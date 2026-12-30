import copy
import importlib.util
import unittest
from pathlib import Path

from ai_cluster_agent.release_attribution import (CAPS, VARIANTS, active_ids, fixed_pools,
    ordinary_orders, rotate_orders, run_variant)
from ai_cluster_agent.release_opportunities import audit_trace
from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_scale import PARAMETERS
from ai_cluster_agent.release_search import Job


def load_script(name):
    path = Path(__file__).resolve().parents[1]/"scripts"/(name+".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify = load_script("verify-release-attribution")
intervention = load_script("check-release-first-choice")


def state(group=(2, 4)):
    jobs = {i:dict(phase="ready", remaining_bytes=8) for i in "abcd"}
    jobs["w"] = dict(phase="queued", remaining_bytes=100, placement=list(group), arrival_us=0)
    return dict(owners={2*k:i for k,i in enumerate("abcd")}, jobs=jobs)


class AttributionTests(unittest.TestCase):
    def jobs(self):
        return [Job(i, 0, (2*k, 2*k+1), 1, 2, 12000+k, 1.2, 1.9)
                for k,i in enumerate("abcd")] + [
            Job("w",0,(2,4),2,3,100,2,2), Job("z",100,(0,1),3,4,100,3,4)]

    def test_plain_budget_and_orders_independent_of_queue(self):
        a, b = state(), state((0,2))
        del b["jobs"]["w"]
        for cap in CAPS:
            plain = ordinary_orders(list("abcd"), cap)
            self.assertEqual(len(plain), cap)
            for snap in (a,b):
                pools = fixed_pools(snap, cap)
                self.assertEqual(pools["search_all"], plain)
                self.assertEqual(len(set(pools["release_set"])), cap)
                self.assertEqual(pools["release_set"][0], ())
            self.assertEqual(fixed_pools(b,cap)["release_set"], plain)

    def test_distinguish_pair_from_owner_only(self):
        snap = state()
        self.assertEqual(fixed_pools(snap,3)["release_set"], [(), ("b","c"), ("c","b")])
        self.assertEqual(fixed_pools(snap,3,True)["release_set"], [(), ("b",), ("c",)])
        self.assertEqual(fixed_pools(snap,3)["search_all"], [(), ("a",), ("b",)])

    def test_full_domain_and_tie_order_identical(self):
        snap = state()
        for i in ("a","d"):
            snap["jobs"][i].update(phase="post", remaining_bytes=0)
        for cap in (5,13):
            pools = fixed_pools(snap,cap)
            self.assertEqual(pools["release_set"], pools["search_all"])
            self.assertEqual(len(pools["release_set"]), 5)

    def test_reject_oversize_group_and_omit_inert_owner(self):
        self.assertEqual(fixed_pools(state((0,2,6)),3)["release_set"], [(),("a",),("b",)])
        snap = state((4,6))
        snap["jobs"]["c"].update(phase="post", remaining_bytes=0)
        self.assertEqual(fixed_pools(snap,3)["release_set"], [(),("a",),("d",)])

    def test_rotate_is_bijection_preserving_arities_and_post(self):
        orders = [(), ("b","c"), ("c","b"), ("a",), ("p","a")]
        active = active_ids(state())
        rotated = rotate_orders(orders,active,1)
        self.assertEqual([len(x) for x in orders], [len(x) for x in rotated])
        self.assertEqual(rotated[-1], ("p","b"))
        self.assertEqual(rotate_orders(rotated,active,-1), orders)

    def test_all_variants_match_uncached_and_exclude_future(self):
        jobs, cache = self.jobs(), {}
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                result = run_variant(jobs, variant, cache)
                self.assertEqual(result, run_variant(jobs, variant, None))
                self.assertNotIn("z", result["audit"][0]["snapshot"]["jobs"])
                audit_trace(jobs, result)
                verify.audit_pools(result, variant)
        self.assertTrue(cache)

    def test_future_placement_cannot_change_an_earlier_choice(self):
        jobs = self.jobs()
        for variant in ("plain_3","guided_3","rotate_left","release_set"):
            a, b = [run_variant(js,variant,{}) for js in (jobs, jobs[:-1])]
            self.assertEqual(a["audit"][0], b["audit"][0])

    def test_tampered_order_or_budget_rejected(self):
        r = run_variant(self.jobs(),"guided_3",{})
        for key in ("attempts","scores"):
            r2 = copy.deepcopy(r)
            pool = next(row["pools"]["release_set"] for row in r2["audit"] if row["pools"])
            if key == "scores":
                pool[key][-1]["order"] = []
            else:
                pool[key] += 1
            with self.assertRaises(ValueError):
                verify.audit_pools(r2,"guided_3")

    def test_paired_savings_sign_and_all_ties(self):
        def rows(x,y):
            return [dict(window=i,mean_jct_us=t,event_trace_digest=str(t)) for i,t in enumerate((x,y))]
        draws = [[0,1]]*40
        a, b = rows(9,10), rows(7,10)
        r = verify.paired(a,b,draws)
        self.assertEqual(r["saved_us"],1)
        self.assertEqual(r["wins_ties_losses"],[1,1,0])
        self.assertEqual(verify.paired(b,b,draws)["descriptive_bootstrap95_us"], [0,0])
        with self.assertRaises(ValueError):
            verify.paired(a,b[::-1],draws)

    def test_first_choice_exchanges_only_the_first_disagreement(self):
        params = [(10336,19),(12913,10),(14201,14),(8007,9)]
        jobs = [Job(i,0,(2*k,2*k+1),1,3,size,1,post)
                for k,(i,(size,post)) in enumerate(zip("abcd",params))]
        jobs.append(Job("w",0,(4,6),1,30,12000,1,30))

        class ExplicitSwitch(FairEngine):
            def choose(self):
                if len(self.audit) == 2:
                    self.policy = "search_all" if self.policy == "release_set" else "release_set"
                return super().choose()

        for first in ("search_all","release_set"):
            engine = intervention.FirstChoice(jobs,first)
            result = engine.run()
            self.assertEqual(engine.split_at, 1)
            expected = ExplicitSwitch(jobs,policy=first,**PARAMETERS).run()
            self.assertEqual(result["events"], expected["events"])
            self.assertEqual(result["jobs"], expected["jobs"])
