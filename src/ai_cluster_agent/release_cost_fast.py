"""Equivalent, window-local implementations of the two step-28 pruned policies."""
import ctypes as ct
from itertools import islice, permutations

from .release_budget import BudgetEngine, Observation, PHASE, P, action

STEPS = ("lazy", "reuse", "packed")


class Fast(BudgetEngine):
    """No prediction memoization. Each score uses current observations."""

    def __init__(self, jobs, capacity, variant, projection, method):
        super().__init__(jobs, capacity, variant, projection)
        if self.mode not in ("plain", "rscs") or method not in STEPS or P["l"] != 2:
            raise ValueError("unsupported policy, order width or optimization")
        self.method = method
        self.last_key = self.last_owners = self.last_ids = None
        self.hits = 0

    def orders(self):
        # This function runs only with >=2 senders, so 1+n^2 is at least 5.
        # Plain depends on active IDs. RSCS depends on the count only via the cap.
        plain = self.mode == "plain"
        if plain or self.cap > 5:
            active = tuple(i for i, s in self.states.items() if s["phase"] in ("ready", "compute"))
            limit = min(self.cap, 1 + len(active)**2)
        else:
            limit = self.cap
        if plain:
            key = active
        else:
            waiting = tuple(islice((i for i, s in self.states.items() if s["phase"] == "queued"),
                                   self.k))
            key = (limit, waiting)
        reuse = self.method != "lazy"
        if reuse and self.last_key == key and (plain or self.owners == self.last_owners):
            self.hits += 1
            return self.last_orders

        # Generate only the necessary prefix. Both candidate and tie order are
        # identical to release_budget.candidates, including post-compute owners.
        result = [()]
        if plain:
            ordered = sorted(active)
            result.extend((i,) for i in ordered[:limit-1])
            if len(result) < limit:
                result.extend(islice(permutations(ordered, 2), limit - len(result)))
        else:
            owners = self.owners
            for q in waiting:
                group = {owners[g] for g in self.jobs[q].placement if g in owners}
                if len(group) == 1:
                    choices = (tuple(group),)
                elif len(group) == 2:
                    a, b = sorted(group)
                    choices = ((a, b), (b, a))
                else:
                    continue
                for order in choices:
                    if order not in result:
                        result.append(order)
                        if len(result) == limit:
                            break
                if len(result) == limit:
                    break
        if reuse:
            self.last_orders, self.last_key = result, key
            if not plain:
                self.last_owners = self.owners.copy()
        return result

    def pack_and_score(self, since, orders):
        # Never enumerate self.jobs: its keys include future arrivals. The
        # observed ID sequence fixes the row layout, tie ranks and static data.
        ids = tuple(i for i, s in self.states.items() if s["phase"] != "done")
        if ids != self.last_ids:
            ranks = {i: k for k, i in enumerate(sorted(ids))}
            self.index = {i: k for k, i in enumerate(ids)}
            self.rows = (Observation * len(ids))()
            self.fields = list(self.rows)
            for i, row in zip(ids, self.fields):
                job = self.jobs[i]
                row.mask = sum(1 << g for g in job.placement)
                row.compute, row.post = job.predicted_compute_us, job.predicted_post_us
                row.rank = ranks[i]
            self.last_ids = ids
        for i, row in zip(ids, self.fields):
            s = self.states[i]
            row.remaining = s["remaining"]
            row.phase = PHASE[s["phase"]]
            row.elapsed = self.now - s.get("phase_start", self.now)
            row.since = since.get(i, 0.)
        prefs = (ct.c_int * (2 * len(orders)))()
        for k, order in enumerate(orders):
            prefs[2*k] = self.index[order[0]] if order else -1
            prefs[2*k+1] = self.index[order[1]] if len(order) == 2 else -1
        scores = (ct.c_double * len(orders))()
        if self.projection.predict(self.rows, len(ids), self.now, prefs, len(orders),
                                   self.chunk_bytes, self.latency, self.bandwidth, self.max_wait,
                                   P["rollout_event_budget"], scores):
            raise RuntimeError("invalid or incomplete projection")
        return list(scores)

    def decide(self):
        since = {i: self.states[i]["ready"] for i in self.ready()}
        overdue = [i for i in since if self.now - since[i] >= self.max_wait]
        if overdue:
            return min(overdue, key=lambda i: (since[i], i)), since, "aged", (), ()
        if len(since) == 1:
            return next(iter(since)), since, "single", (), ()
        base = self.base(since)
        orders = self.orders()
        if len(orders) == 1:
            return base, since, "empty", orders, ()
        if all(action(o, since, base) == base for o in orders[1:]):
            return base, since, "same", orders, ()
        costs = (self.pack_and_score(since, orders) if self.method == "packed"
                 else self.projection(self.snapshot(), since, orders))
        best = orders[costs.index(min(costs))]
        return action(best, since, base), since, "scored", orders, costs
