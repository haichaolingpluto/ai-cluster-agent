"""Step 29. Instrument the frozen, symmetrically pruned step-28 policies."""
import importlib.util
from pathlib import Path
from time import perf_counter_ns as tick

from .release_budget import BudgetEngine, Projection, action, candidates
from .release_opportunities import check

OLD_SCRIPT = Path("scripts/check-budget-pruning.py")
STAGES = ("ready", "snapshot", "orders", "skip", "pack", "predict", "select", "other")
MODES = ("plain", "rscs")


def load_control():
    spec = importlib.util.spec_from_file_location("step28_pruning", OLD_SCRIPT)
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    return control


class TimedProjection(Projection):
    """Mark the native call inside the original, unchanged Projection.__call__."""
    def __init__(self, library):
        super().__init__(library)
        self.native = self.predict
        self.predict = self.timed_predict

    def timed_predict(self, *args):
        self.start = tick()
        result = self.native(*args)
        self.end = tick()
        return result


class Profile(BudgetEngine):
    """Observe one policy on its own or the other policy's decision states.

    The measured code uses only the current state. In a shadow run, an independent
    copy of the original rule chooses the actual send after the timer stops.
    Neither the shadow recommendations nor timing values enter later choices.
    """
    def __init__(self, jobs, capacity, variant, projection, control, driver):
        super().__init__(jobs, capacity, variant, projection)
        self.driver = driver
        self.control = control
        self.samples = []

    def decide(self):
        t0 = tick()
        since = {i: self.states[i]["ready"] for i in self.ready()}
        overdue = [i for i in since if self.now - since[i] >= self.max_wait]
        if overdue or len(since) == 1:
            sender = (min(overdue, key=lambda i: (since[i], i)) if overdue else next(iter(since)))
            self.marks = (tick()-t0, 0, 0, 0, 0, 0, 0)
            return sender, since, "aged" if overdue else "single", (), ()
        base = self.base(since)
        t1 = tick()
        snap = self.snapshot()
        t2 = tick()
        orders = candidates(snap, self.mode, self.cap)
        t3 = tick()
        if len(orders) == 1 or all(action(o, since, base) == base for o in orders[1:]):
            self.marks = (t1-t0, t2-t1, t3-t2, tick()-t3, 0, 0, 0)
            return base, since, "empty" if len(orders) == 1 else "same", orders, ()
        t4 = tick()
        costs = self.projection(snap, since, orders)
        best = orders[costs.index(min(costs))]
        sender = action(best, since, base)
        t7 = tick()
        t5, t6 = self.projection.start, self.projection.end
        self.marks = (t1-t0, t2-t1, t3-t2, t4-t3, t5-t4, t6-t5, t7-t6)
        return sender, since, "scored", orders, costs

    def choose(self):
        sender = super().choose()
        wall, _ = self.times[-1]
        residual = wall - sum(self.marks)
        check(residual >= 0, "invalid timer nesting")
        _, count, reason, orders, costs = self.decisions[-1]
        # Offline work counters. No observed future events or realized durations.
        unfinished = [s for s in self.states.values() if s["phase"] != "done"]
        chunks = sum((s["remaining"] + self.chunk_bytes-1)//self.chunk_bytes for s in unfinished)
        computes = sum(s["phase"] in ("queued", "compute") for s in unfinished)
        n = len(unfinished)
        # Each forecast simulates the remaining receives, computes and releases.
        # Coincident events can share one clock advance, so this is a proxy.
        work = n * (chunks + computes + n) * len(costs)
        self.samples.append((count, reason, n, chunks, len(orders), len(costs), work,
                             *self.marks, residual))
        if self.mode != self.driver:
            observed, self.mode = self.mode, self.driver
            sender, ready, reason, orders, costs = self.control.decide(self)
            self.mode = observed
            self.decisions[-1] = (sender, len(ready), reason, orders, costs)
        return sender


def verify(result, old, jobs):
    """The step-28 primary plain pool scored even when pruning was possible."""
    check(result["events"] == old["events"] and result["jobs"] == old["jobs"],
          "execution differs from step 28")
    ready, choices = set(), iter(zip(result["decisions"], old["decisions"], strict=True))
    remaining = {j.id: j.payload_bytes for j in jobs}
    for e in result["events"]:
        kind, i = e["event"], e["job"]
        if kind == "compute_done":
            ready.add(i)
        elif kind == "receive":
            remaining[i] -= e["bytes"]
            if remaining[i]:
                ready.add(i)
        elif kind == "send":
            (sender, count, reason, orders, scores), ref = next(choices)
            check(sender == i == ref[0] and len(ready) == count == ref[1] and
                  list(map(list, orders)) == ref[3], "pool, readiness or sender changed")
            if reason == "same":
                check(ref[2] == "scored" and not scores and
                      all(action(order, ready, sender) == sender for order in orders),
                      "invalid pruning")
            else:
                check(reason == ref[2] and list(scores) == ref[4], "scores differ")
            ready.remove(i)
    check(next(choices, None) is None and not ready and not any(remaining.values()),
          "incomplete actions")


