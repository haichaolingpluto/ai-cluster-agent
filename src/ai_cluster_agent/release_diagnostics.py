"""OFFLINE development diagnostics. True durations never select live actions.

The policy chooses first. Diagnostics clone only arrived, unfinished jobs and
write separately labelled counterfactual scores. No future arrival is replayed.
"""
import copy
from collections import Counter
from dataclasses import replace
from itertools import permutations

from .release_fair import CountedEngine, FairEngine


def prediction_variant(jobs, variant):
    """Synthetic input generation, not a measured/trained predictor."""
    if variant not in {"original", "half_error", "double_error", "constant_compute",
                       "constant_post", "constant_both"}:
        raise ValueError("unknown prediction variant")
    result = []
    for j in jobs:
        compute, post = j.predicted_compute_us, j.predicted_post_us
        if variant in {"half_error", "double_error"}:
            scale = .5 if variant == "half_error" else 2.
            compute = j.compute_us + scale * (compute-j.compute_us)
            post = j.post_us + scale * (post-j.post_us)
        if variant in {"constant_compute", "constant_both"}:
            compute = 100.
        if variant in {"constant_post", "constant_both"}:
            post = 16.
        result.append(replace(j, predicted_compute_us=compute, predicted_post_us=post))
    return result


def opportunity(snapshot, k=6, l=2):
    states = snapshot["jobs"]
    owners = {int(g): i for g, i in snapshot["owners"].items()}
    ready = {i for i, s in states.items() if s["phase"] == "ready"}
    waiting = sorted((i for i,s in states.items() if s["phase"] == "queued"),
                     key=lambda i: (states[i]["arrival_us"], i))
    groups = []
    for index, i in enumerate(waiting):
        group = sorted({owners[g] for g in states[i]["placement"] if g in owners})
        groups.append({"waiting_job": i, "owners": group, "ready_owners": sorted(set(group)&ready),
                       "within_k": index < k, "within_l": 1 <= len(group) <= l})
    return {"ready_count": len(ready), "waiting_count": len(waiting), "groups": groups,
            "has_multi_owner": any(len(g["owners"]) >= 2 for g in groups),
            "has_multi_ready_owner": any(len(g["ready_owners"]) >= 2 for g in groups),
            "multi_owner_in_k_l": any(g["within_k"] and g["within_l"] and len(g["owners"]) >= 2
                                       for g in groups)}


class _Continuation(CountedEngine):
    def __init__(self, *args, forced_first=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.forced_first = forced_first

    def choose(self):
        if self.forced_first is not None:
            action, self.forced_first = self.forced_first, None
            if action not in self.ready():
                raise ValueError("forced action is not ready")
            return action
        return super().choose()


def offline_clone(engine, truth=False, policy="shortest", first=None):
    if engine.link is not None:
        raise ValueError("offline diagnosis requires idle link")
    ids = [i for i,s in engine.states.items() if s["phase"] != "done"]
    jobs = [engine.jobs[i] if truth else replace(engine.jobs[i],
            compute_us=engine.jobs[i].predicted_compute_us,
            post_us=engine.jobs[i].predicted_post_us) for i in ids]
    clone = _Continuation(jobs, capacity=engine.capacity, bandwidth=engine.bandwidth,
                          chunk_bytes=engine.chunk_bytes, latency=engine.latency,
                          max_wait=engine.max_wait, policy=policy,
                          event_budget=engine.rollout_event_budget, record=False,
                          forced_first=first)
    clone.pending, clone.now, clone.owners = [], engine.now, engine.owners.copy()
    clone.states = {i: copy.deepcopy(engine.states[i]) for i in ids}
    if not truth:
        for i,s in clone.states.items():
            if s["phase"] in {"compute", "post"}:
                duration = clone.jobs[i].compute_us if s["phase"] == "compute" else clone.jobs[i].post_us
                s["end"] = engine.now + max(0., duration-(engine.now-s["phase_start"]))
    return clone


def offline_cost(engine, truth=False, order=None, policy="shortest", first=None):
    clone = offline_clone(engine, truth=truth, policy=policy, first=first)
    clone.execute(order=order)
    return sum(s["finish"]-engine.now for s in clone.states.values())


class _ForcedFirstReplan(FairEngine):
    def __init__(self, *args, forced_first, **kwargs):
        super().__init__(*args, **kwargs)
        self.forced_first = forced_first

    def choose(self):
        if self.forced_first is not None:
            action, self.forced_first = self.forced_first, None
            if action not in self.ready():
                raise ValueError("forced action is not ready")
            return action
        return super().choose()


def offline_replan_cost(engine, first):
    """Single-action offline intervention, then the unchanged predicted policy.

    True times advance the clone's simulator; subsequent choices still observe
    the original predictions. Only currently arrived jobs are included.
    """
    source = offline_clone(engine, truth=True)
    e = _ForcedFirstReplan(list(source.jobs.values()), forced_first=first,
                          capacity=engine.capacity, bandwidth=engine.bandwidth,
                          chunk_bytes=engine.chunk_bytes, latency=engine.latency,
                          max_wait=engine.max_wait, policy=engine.policy,
                          k=engine.k, l=engine.l, epsilon=engine.epsilon,
                          event_budget=engine.event_budget, record=False,
                          rollout_budget=engine.rollout_budget,
                          rollout_event_budget=engine.rollout_event_budget,
                          skip_forced=engine.skip_forced)
    e.pending, e.now, e.owners, e.states = [], source.now, source.owners, source.states
    e.execute()
    return sum(s["finish"]-engine.now for s in e.states.values())


def diagnose_choice(engine, chosen):
    """Called AFTER action selection; never returns an action to the policy."""
    pools = engine.pools()
    orders = list(dict.fromkeys(pools["release_set"] + pools["search_all"]))
    # Bounded offline expansion: all active owner orders of length <= 3.
    # Includes post owners as the original release pool can include them.
    active = sorted(set(engine.owners.values()))
    if len(active) > 4:
        raise ValueError("offline enumeration bounded to four active owners")
    for n in range(1, min(3, len(active))+1):
        for order in permutations(active, n):
            if order not in orders:
                orders.append(order)
    scores = []
    for order in orders:
        scores.append({"order": list(order), "next_action": engine.preferred(order),
                       "in_release_pool": order in pools["release_set"],
                       "in_unguided_pool": order in pools["search_all"],
                       "predicted_persistent_order_cost": offline_cost(engine, order=order),
                       "offline_true_persistent_order_cost": offline_cost(engine, truth=True, order=order)})
    inherit_action = offline_clone(engine, policy="inherit").choose()
    one_step = []
    for action in sorted(engine.ready()):
        one_step.append({"action": action,
                         "predicted_first_then_shortest_cost": offline_cost(engine, first=action),
                         "offline_true_first_then_shortest_cost": offline_cost(engine, truth=True, first=action),
                         "offline_true_first_then_inherit_cost": offline_cost(engine, truth=True, first=action, policy="inherit"),
                         "offline_first_then_original_predicted_replan_cost": offline_replan_cost(engine, first=action)})
    return {"time_us": engine.now, "observed_ids": sorted(engine.snapshot()["jobs"]),
            "chosen_action": chosen, "inherit_action_same_state": inherit_action,
            "base_action": engine.preferred(), "scores": scores, "one_step": one_step,
            "predicted_dynamic_inherit_cost": offline_cost(engine, policy="inherit"),
            "offline_true_dynamic_inherit_cost": offline_cost(engine, truth=True, policy="inherit")}


class DiagnosticEngine(FairEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offline_diagnostics = []

    def choose(self):
        chosen = super().choose()
        # The chosen action is final before any hidden-state diagnosis is read.
        if len(self.ready()) > 1 and not self.audit[-1]["aged"]:
            self.offline_diagnostics.append(diagnose_choice(self, chosen))
        return chosen


def summarize_opportunities(result):
    counts = Counter()
    rows = []
    for index, row in enumerate(result["audit"]):
        info = opportunity(row["snapshot"])
        info.update(decision=index, time_us=row["time_us"], skip_reason=row["skip_reason"])
        rows.append(info)
        counts["decisions"] += 1
        counts["single_ready"] += info["ready_count"] == 1
        counts["multiple_ready"] += info["ready_count"] > 1
        counts["search_performed"] += bool(row["pools"])
        counts["baseline_only"] += row["skip_reason"] == "baseline_only"
        for key in ("has_multi_owner", "has_multi_ready_owner", "multi_owner_in_k_l"):
            counts[key] += info[key]
            counts["multiple_ready_and_"+key] += info["ready_count"] > 1 and info[key]
        for g in info["groups"]:
            counts["waiting_group_observations"] += 1
            counts["group_beyond_k"] += not g["within_k"]
            counts["group_owner_count_"+str(len(g["owners"]))] += 1
            counts["group_beyond_l"] += len(g["owners"]) > 2
    return {"counts": dict(counts), "rows": rows}
