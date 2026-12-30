"""Step 28. Independent search budgets, one policy per run, no score cache."""
import ctypes as ct
import hashlib
from dataclasses import replace
from itertools import islice, permutations
from time import perf_counter_ns, thread_time_ns

from .release_attribution import tasks
from .release_scale import PARAMETERS as P
from .release_search import Engine

CAPACITIES = (8, 16, 32)
BUDGETS = (2, 3, 4, 5, 7, 9, 13)
MODES = ("rscs", "skip", "plain", "reverse", "guided", "owners")
VARIANTS = ("shortest", "inherit") + tuple(f"{m}_{b}" for b in BUDGETS for m in MODES)
TOLERANCES = (0.5, 1., 2.)
REPEATS = 5


def remap(job, capacity):
    if capacity not in CAPACITIES:
        raise ValueError("unsupported simulated capacity")
    offset = hashlib.sha256(("release-search/" + job.id).encode()).digest()[7] % capacity
    placement = tuple((offset + i) % capacity for i in range(len(job.placement)))
    if tuple(i % 8 for i in placement) != job.placement:
        raise ValueError("placement diverged from frozen profile")
    return replace(job, placement=placement)


def inputs():
    for scenario, index, jobs in tasks():
        if scenario == "w48-x1":
            for capacity in CAPACITIES:
                yield capacity, index, [remap(j, capacity) for j in jobs]


class Observation(ct.Structure):
    _fields_ = [("mask", ct.c_uint64), ("remaining", ct.c_uint64),
                ("compute", ct.c_double), ("post", ct.c_double),
                ("elapsed", ct.c_double), ("since", ct.c_double),
                ("phase", ct.c_int), ("rank", ct.c_int)]


PHASE = {"queued": 0, "compute": 1, "ready": 2, "post": 3}


class Projection:
    """Only accepts observations, readiness timestamps and static priorities."""
    def __init__(self, library):
        self.predict = ct.CDLL(str(library.resolve())).predict
        self.predict.argtypes = (ct.POINTER(Observation), ct.c_int, ct.c_double,
                                 ct.POINTER(ct.c_int), ct.c_int, ct.c_int, ct.c_double,
                                 ct.c_double, ct.c_double, ct.c_int, ct.POINTER(ct.c_double))
        self.predict.restype = ct.c_int

    def __call__(self, snap, since, orders):
        jobs = snap["jobs"]
        indices = {i: k for k, i in enumerate(jobs)}
        rank = {i: k for k, i in enumerate(sorted(jobs))}
        rows = (Observation * len(jobs))()
        for i, s in jobs.items():
            rows[indices[i]] = Observation(
                sum(1 << g for g in s["placement"]), s["remaining_bytes"],
                s["predicted_compute_us"], s["predicted_post_us"], s["elapsed_us"],
                since.get(i, 0.), PHASE[s["phase"]], rank[i])
        preferences = (ct.c_int * (2 * len(orders)))()
        for k, order in enumerate(orders):
            preferences[2*k] = indices[order[0]] if order else -1
            preferences[2*k + 1] = indices[order[1]] if len(order) == 2 else -1
        scores = (ct.c_double * len(orders))()
        failed = self.predict(rows, len(jobs), snap["time_us"], preferences, len(orders),
                              P["chunk_bytes"], P["latency"], P["bandwidth"], P["max_wait"],
                              P["rollout_event_budget"], scores)
        if failed:
            raise RuntimeError("invalid or incomplete projection")
        return list(scores)


def candidates(snap, mode, cap):
    """RSCS keeps its natural length. Controls fill slots up to the domain size."""
    jobs, owners = snap["jobs"], snap["owners"]
    active = sorted((i for i, s in jobs.items() if s["phase"] in ("compute", "ready")),
                    reverse=mode == "reverse")
    limit = min(cap, 1 + len(active)**2)
    selected = {(): None}
    sparse = mode in ("rscs", "skip")
    if mode not in ("plain", "reverse"):
        # Engine inserts jobs in (arrival, ID) order and never reorders them.
        waiting = (i for i, s in jobs.items() if s["phase"] == "queued")
        for q in islice(waiting, P["k"]):
            group = {owners[g] for g in jobs[q]["placement"] if g in owners}
            if not 1 <= len(group) <= P["l"]:
                continue
            if not sparse:
                group.intersection_update(active)
            width = 1 if mode == "owners" else len(group)
            for order in permutations(sorted(group), width):
                selected[order] = None
                if len(selected) == limit:
                    break
            if len(selected) == limit:
                break
    if sparse:
        return list(selected)
    for width in (1, 2):
        for order in permutations(active, width):
            if len(selected) >= limit:
                break
            selected[order] = None
    # Reverse changes the chosen subset, never the tie rule.
    return sorted(selected, key=lambda order: (len(order), order))


def action(order, since, base):
    return next((i for i in order if i in since), base)


class BudgetEngine(Engine):
    def __init__(self, jobs, capacity, variant, projection, audit=False):
        if variant not in VARIANTS or capacity not in CAPACITIES:
            raise ValueError("unsupported budget variant or capacity")
        if len(jobs) > 48 or any(not 0 < j.payload_bytes < 2**64 or
                                 min(j.predicted_compute_us, j.predicted_post_us) <= 0
                                 for j in jobs):
            raise ValueError("projection requires positive payload and estimates, <=48 jobs")
        args = {k: v for k, v in P.items() if k not in
                ("capacity", "rollout_budget", "rollout_event_budget", "skip_forced")}
        super().__init__(jobs, capacity=capacity, **args)
        self.policy = variant
        mode, _, budget = variant.partition("_")
        self.mode, self.cap = mode, int(budget or "0")
        self.projection = projection
        self.capture = audit
        self.audit, self.times = [], []

    def decide(self):
        since = {i: self.states[i]["ready"] for i in self.ready()}
        overdue = [i for i in since if self.now - since[i] >= self.max_wait]
        if overdue:
            sender = min(overdue, key=lambda i: (since[i], i))
            return sender, since, "aged", (), ()
        if len(since) == 1:
            return next(iter(since)), since, "single", (), ()
        base = self.base(since)
        if self.mode == "inherit":
            for q in self.waiting():
                match = {self.owners.get(g) for g in self.jobs[q].placement}.intersection(since)
                if match:
                    return self.base(match), since, "simple", (), ()
        if not self.cap:
            return base, since, "simple", (), ()
        snap = self.snapshot()
        orders = candidates(snap, self.mode, self.cap)
        if len(orders) == 1:
            return base, since, "empty", orders, ()
        if self.mode == "skip" and all(action(o, since, base) == base for o in orders[1:]):
            return base, since, "same", orders, ()
        costs = self.projection(snap, since, orders)
        best = orders[costs.index(min(costs))]
        return action(best, since, base), since, "scored", orders, costs

    def choose(self):
        cpu = thread_time_ns()
        start = perf_counter_ns()
        sender, since, reason, orders, costs = self.decide()
        wall = perf_counter_ns() - start
        cpu = thread_time_ns() - cpu
        self.times.append((wall, cpu))
        # Evidence collection and checks are outside the measured interval.
        self.candidate_evaluations += len(costs)
        self.decisions.append((sender, len(since), reason, orders, costs))
        if self.capture:
            self.audit.append(dict(policy=self.policy, time_us=self.now, snapshot=self.snapshot(),
                                   since=since, reason=reason, orders=orders, costs=costs))
        return sender

    def run(self):
        result = super().run()
        result["metrics"]["decisions"] = len(self.decisions)
        if self.capture:
            result["audit"] = self.audit
        return result
