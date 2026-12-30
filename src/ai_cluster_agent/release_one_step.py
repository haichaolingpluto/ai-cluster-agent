"""One legal chunk followed by an explicit reference policy in prediction.

This is a baseline-relative rollout control, not a release-set innovation.
The real controller replans after each chunk; the score is a reference-policy
counterfactual, never a promise of the eventual replanned completion time.
"""
import math
from time import perf_counter_ns

from .release_fair import CountedEngine
from .release_search import Job


REFERENCES = ("shortest", "inherit")


def reference_action(observed, reference, max_wait):
    if reference not in REFERENCES:
        raise ValueError("unknown continuation")
    jobs = observed["jobs"]
    ownership = {int(g): i for g,i in observed["owners"].items()}
    ready = [i for i,s in jobs.items() if s["phase"] == "ready"]
    if not ready:
        raise ValueError("no ready sender")
    overdue = [i for i in ready if observed["time_us"]-jobs[i]["ready_since_us"] >= max_wait]
    if overdue:
        return min(overdue, key=lambda i: (jobs[i]["ready_since_us"], i))
    short = lambda ids: min(ids, key=lambda i: (jobs[i]["remaining_bytes"], i))
    if reference == "inherit":
        for q in sorted((i for i,s in jobs.items() if s["phase"] == "queued"),
                        key=lambda i: (jobs[i]["arrival_us"], i)):
            owners = {ownership[g] for g in jobs[q]["placement"] if g in ownership}
            match = [i for i in ready if i in owners]
            if match:
                return short(match)
    return short(ready)


class ReferenceContinuation(CountedEngine):
    """Internal prediction engine: force exactly one chunk, then reference."""
    def __init__(self, *args, first_action, **kwargs):
        super().__init__(*args, **kwargs)
        self.first_action = first_action

    def choose(self):
        if self.first_action is not None:
            action, self.first_action = self.first_action, None
            if action not in self.ready():
                raise ValueError("first action is not ready")
            return action
        return super().choose()


def projected_engine(observed, *, reference, first_action, capacity, bandwidth,
                     chunk_bytes, latency, max_wait, event_budget, record=False):
    """Build solely from explicit observation; no simulator jobs/state access."""
    if reference not in REFERENCES:
        raise ValueError("unknown continuation")
    now, states = observed["time_us"], observed["jobs"]
    if first_action not in states or states[first_action]["phase"] != "ready":
        raise ValueError("first action is not observed ready")
    jobs = [Job(i, s["arrival_us"], tuple(s["placement"]), s["predicted_compute_us"],
                s["predicted_post_us"], s["input_bytes_per_rank"],
                s["predicted_compute_us"], s["predicted_post_us"]) for i,s in states.items()]
    e = ReferenceContinuation(jobs, capacity=capacity, bandwidth=bandwidth,
                              chunk_bytes=chunk_bytes, latency=latency, max_wait=max_wait,
                              policy=reference, event_budget=event_budget, record=record,
                              first_action=first_action)
    e.pending, e.now = [], now
    e.owners = {int(g): i for g,i in observed["owners"].items()}
    e.states = {}
    for i,s in states.items():
        if s["arrival_us"] > now:
            raise ValueError("future job in observation")
        phase = s["phase"]
        if phase not in {"queued", "compute", "ready", "post"}:
            raise ValueError("invalid phase at idle-link boundary")
        projected = dict(phase=phase, remaining=s["remaining_bytes"])
        if phase == "ready":
            projected["ready"] = s["ready_since_us"]
        if phase in {"compute", "post"}:
            duration = s["predicted_compute_us"] if phase == "compute" else s["predicted_post_us"]
            projected.update(phase_start=now-s["elapsed_us"], end=now+max(0., duration-s["elapsed_us"]))
        e.states[i] = projected
    return e


class OneStepEngine(CountedEngine):
    def __init__(self, jobs, *, continuation="inherit", guidance="unguided",
                 action_budget=4, rollout_event_budget=200000, epsilon=0., **kwargs):
        if continuation not in REFERENCES or guidance not in {"unguided", "owner_order"}:
            raise ValueError("invalid continuation or guidance")
        if type(action_budget) is not int or action_budget < 1:
            raise ValueError("positive integer action budget required")
        if type(rollout_event_budget) is not int or rollout_event_budget < 1:
            raise ValueError("positive integer rollout event budget required")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("invalid epsilon")
        super().__init__(jobs, policy=continuation, epsilon=epsilon, **kwargs)
        self.continuation, self.guidance = continuation, guidance
        self.action_budget, self.rollout_event_budget = action_budget, rollout_event_budget
        self.audit, self.rollout_attempts, self.rollout_events = [], 0, 0

    def observation(self):
        if self.link is not None:
            raise ValueError("one-step choice requires idle link")
        result = self.snapshot()
        for i,s in result["jobs"].items():
            s["input_bytes_per_rank"] = self.jobs[i].input_bytes_per_rank
            if s["phase"] == "ready":
                s["ready_since_us"] = self.states[i]["ready"]
        return result

    def actions(self, observed):
        # Full observed-ready domain or fail closed. The budget never depends
        # on waiting groups, and owner guidance only changes evaluation order.
        ready = sorted(i for i,s in observed["jobs"].items() if s["phase"] == "ready")
        if self.guidance == "unguided":
            return ready
        ordered = []
        jobs = observed["jobs"]
        ownership = {int(g): i for g,i in observed["owners"].items()}
        for q in sorted((i for i,s in jobs.items() if s["phase"] == "queued"),
                        key=lambda i: (jobs[i]["arrival_us"], i)):
            owners = {ownership[g] for g in jobs[q]["placement"] if g in ownership}
            for i in ready:
                if i in owners and i not in ordered:
                    ordered.append(i)
        return ordered + [i for i in ready if i not in ordered]

    def score(self, observed, action, reference):
        e = projected_engine(observed, reference=reference, first_action=action,
                             capacity=self.capacity, bandwidth=self.bandwidth,
                             chunk_bytes=self.chunk_bytes, latency=self.latency,
                             max_wait=self.max_wait, event_budget=self.rollout_event_budget)
        self.rollout_attempts += 1
        try:
            e.execute()
            self.candidate_evaluations += 1
            return sum(s["finish"]-observed["time_us"] for s in e.states.values())
        finally:
            self.rollout_events += sum(e.event_counts.values())

    def choose(self):
        start = perf_counter_ns()
        observed = self.observation()
        bases = {r: reference_action(observed, r, self.max_wait) for r in REFERENCES}
        action = bases[self.continuation]
        row = dict(time_us=self.now, continuation=self.continuation, guidance=self.guidance,
                   reference_actions=bases, chosen=action, predicted_gain=0.,
                   skip_reason=None, fallback=None, scores={}, rollout_attempts=0, rollout_events=0)
        before_attempts, before_events = self.rollout_attempts, self.rollout_events
        try:
            actions = self.actions(observed)
            row["candidate_actions"] = actions
            if any(self.now-self.states[i]["ready"] >= self.max_wait for i in actions):
                row["skip_reason"] = "aging_override"
            elif len(actions) == 1:
                row["skip_reason"] = "single_ready"
            elif len(actions) > self.action_budget:
                row["fallback"] = "ready_actions_exceed_fixed_budget"
            else:
                row["snapshot"] = observed
                # Both continuations evaluated on the same snapshot and full
                # action domain. No hidden truth, shared-score cache or padding.
                for reference in REFERENCES:
                    scores = []
                    for candidate in actions:
                        try:
                            cost = self.score(observed, candidate, reference)
                        except RuntimeError:
                            cost = None
                            row["fallback"] = "rollout_budget_or_no_progress"
                        scores.append(dict(action=candidate, predicted_cost=cost))
                    row["scores"][reference] = scores
                if row["fallback"] is None:
                    costs = {s["action"]: s["predicted_cost"] for s in row["scores"][self.continuation]}
                    best = min(costs, key=lambda i: (costs[i], i != action, i))
                    gain = costs[action]-costs[best]
                    if gain > self.epsilon+1e-8:
                        action, row["predicted_gain"] = best, gain
            row["chosen"] = action
            return action
        finally:
            row["host_decision_ns"] = perf_counter_ns()-start
            row["rollout_attempts"] = self.rollout_attempts-before_attempts
            row["rollout_events"] = self.rollout_events-before_events
            self.audit.append(row)

    def run(self):
        result = super().run()
        result["policy"] = "one_step_"+self.continuation+"_"+self.guidance
        result["audit"] = self.audit
        result["metrics"].update(decisions=len(self.audit),
            switches=sum(r["chosen"] != r["reference_actions"][self.continuation] for r in self.audit),
            fallbacks=sum(r["fallback"] is not None for r in self.audit),
            scored_decisions=sum(bool(r["scores"]) for r in self.audit),
            rollout_attempts=self.rollout_attempts, rollout_events=self.rollout_events,
            host_decision_ns=sum(r["host_decision_ns"] for r in self.audit),
            max_host_decision_ns=max((r["host_decision_ns"] for r in self.audit), default=0))
        return result
