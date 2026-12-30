"""Development-only matched-rollout comparison on the legacy synthetic engine.

Both candidate pools are evaluated on EACH search snapshot with the same number
of distinct orders. Only the selected pool controls the action. This diagnostic
costs twice a deployable search; it does not equalize event work or host time.
"""
import copy
from collections import Counter
from itertools import permutations
from time import perf_counter_ns

from .release_search import Engine, Job


class CountedEngine(Engine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_counts = Counter()

    def log(self, event, **values):
        self.event_counts[event] += 1
        super().log(event, **values)


class FairEngine(CountedEngine):
    def __init__(self, *args, rollout_budget=13, rollout_event_budget=200000,
                 skip_forced=True, **kwargs):
        super().__init__(*args, **kwargs)
        if type(rollout_budget) is not int or rollout_budget < 1:
            raise ValueError("positive integer rollout budget required")
        if type(rollout_event_budget) is not int or rollout_event_budget < 1:
            raise ValueError("positive integer rollout event budget required")
        self.rollout_budget = rollout_budget
        self.rollout_event_budget = rollout_event_budget
        self.skip_forced = skip_forced
        self.audit = []
        self.rollout_events = 0
        self.rollout_attempts = 0
        self.decision_ns = []

    def pools(self):
        release = [()]
        for q in self.waiting()[:self.k]:
            owners = sorted({self.owners[g] for g in self.jobs[q].placement if g in self.owners})
            if 1 <= len(owners) <= self.l:
                for order in permutations(owners):
                    if order not in release:
                        release.append(order)
        # Same preference-order action language, without waiting-owner guidance.
        active = sorted(i for i, s in self.states.items()
                        if s["phase"] in {"compute", "ready", "post"} and s["remaining"] > 0)
        unguided = [()]
        for n in range(1, self.l + 1):
            for order in permutations(active, n):
                if len(unguided) >= self.rollout_budget:
                    break
                unguided.append(order)
            if len(unguided) >= self.rollout_budget:
                break
        budget = min(self.rollout_budget, len(release), len(unguided))
        return {"release_set": release[:budget], "search_all": unguided[:budget]}

    def rollout(self, order):
        observed = [i for i, s in self.states.items() if s["phase"] != "done"]
        estimates = [Job(i, self.jobs[i].arrival_us, self.jobs[i].placement,
                         self.jobs[i].predicted_compute_us, self.jobs[i].predicted_post_us,
                         self.jobs[i].input_bytes_per_rank, self.jobs[i].predicted_compute_us,
                         self.jobs[i].predicted_post_us) for i in observed]
        e = CountedEngine(estimates, self.capacity, self.bandwidth, self.chunk_bytes,
                          self.latency, self.max_wait,
                          event_budget=self.rollout_event_budget, record=False)
        e.pending, e.now, e.owners = [], self.now, self.owners.copy()
        e.states = {i: copy.deepcopy(self.states[i]) for i in observed}
        assert self.link is None
        for i, s in e.states.items():
            if s["phase"] in {"compute", "post"}:
                predicted = e.jobs[i].compute_us if s["phase"] == "compute" else e.jobs[i].post_us
                s["end"] = self.now + max(0., predicted - (self.now - s["phase_start"]))
        self.rollout_attempts += 1
        try:
            e.execute(order=order)
            self.candidate_evaluations += 1
            return sum(s["finish"] - self.now for s in e.states.values())
        finally:
            self.rollout_events += sum(e.event_counts.values())

    def choose(self):
        start = perf_counter_ns()
        row = {"time_us": self.now, "policy": self.policy,
               "snapshot": self.snapshot(),
               "aged": False, "fallback": None, "skip_reason": None, "pools": {}}
        try:
            overdue = [i for i in self.ready() if self.now-self.states[i]["ready"] >= self.max_wait]
            if overdue:
                row["aged"] = True
                return min(overdue, key=lambda i: (self.states[i]["ready"], i))
            if self.policy not in {"search_all", "release_set"}:
                return super().choose()
            if self.skip_forced and len(self.ready()) == 1:
                row["skip_reason"] = "single_legal_sender"
                return self.ready()[0]
            pools = self.pools()
            if self.skip_forced and all(len(orders) == 1 for orders in pools.values()):
                row["skip_reason"] = "baseline_only"
                return self.preferred()
            for name, orders in pools.items():
                scores = []
                before = self.rollout_events
                for order in orders:
                    try:
                        score = self.rollout(order)
                    except RuntimeError:
                        score = None
                        row["fallback"] = "rollout_budget_or_no_progress"
                    scores.append({"order": list(order), "cost": score})
                row["pools"][name] = {"scores": scores, "attempts": len(orders),
                                      "events": self.rollout_events-before}
            if row["fallback"]:
                return self.preferred()
            scores = row["pools"][self.policy]["scores"]
            best = min(scores, key=lambda s: s["cost"])
            order = best["order"] if scores[0]["cost"]-best["cost"] > self.epsilon else ()
            return self.preferred(order)
        finally:
            row["host_decision_ns"] = perf_counter_ns()-start
            self.decision_ns.append(row["host_decision_ns"])
            self.audit.append(row)

    def run(self):
        result = super().run()
        result["audit"] = self.audit
        result["metrics"].update(
            decisions=len(self.audit), aged_decisions=sum(r["aged"] for r in self.audit),
            fallback_decisions=sum(r["fallback"] is not None for r in self.audit),
            skipped_search_decisions=sum(r["skip_reason"] is not None for r in self.audit),
            rollout_attempts=self.rollout_attempts, rollout_events=self.rollout_events,
            host_decision_ns=sum(self.decision_ns),
            max_host_decision_ns=max(self.decision_ns, default=0),
            actual_events=sum(self.event_counts.values()))
        return result
