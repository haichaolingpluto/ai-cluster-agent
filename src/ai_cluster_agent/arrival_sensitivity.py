"""Arrival-only transformation and post-choice diagnostics for development.

No diagnostics, including simulator-known future counts, feed policy decisions.
"""
import math
from dataclasses import replace

from .release_fair import FairEngine
from .release_one_step import OneStepEngine


def scale_arrivals(jobs, factor):
    if isinstance(factor, bool) or not math.isfinite(factor) or factor <= 0:
        raise ValueError("positive finite arrival factor required")
    return [replace(j, arrival_us=j.arrival_us*factor) for j in jobs]


class ArrivalAuditMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arrival_audit = []

    def choose(self):
        observed = self.snapshot()
        action = super().choose()
        # Selection is final before these offline diagnostics are constructed.
        states, owners = observed["jobs"], observed["owners"]
        ready = sorted(i for i,s in states.items() if s["phase"] == "ready")
        groups = [{"job": i, "owners": sorted({owners[g] for g in s["placement"] if g in owners})}
                  for i,s in states.items() if s["phase"] == "queued"]
        self.arrival_audit.append({"time_us": self.now, "chosen": action,
            "observed_ids": sorted(states), "ready_ids": ready, "waiting_groups": groups,
            "offline_future_count": sum(j.arrival_us > self.now for j in self.jobs.values())})
        return action

    def run(self):
        result = super().run()
        result["arrival_audit"] = self.arrival_audit
        first = next(e["time_us"] for e in result["events"] if e["event"] == "send")
        result["arrival_metrics"] = {
            "arrival_span_us": max(j.arrival_us for j in self.jobs.values())-min(j.arrival_us for j in self.jobs.values()),
            "first_send_us": first,
            "arrived_by_first_send": sum(j.arrival_us <= first for j in self.jobs.values()),
            "decisions": len(self.arrival_audit),
            "single_ready": sum(len(r["ready_ids"]) == 1 for r in self.arrival_audit),
            "multiple_ready": sum(len(r["ready_ids"]) > 1 for r in self.arrival_audit),
            "multi_owner": sum(any(len(g["owners"]) >= 2 for g in r["waiting_groups"]) for r in self.arrival_audit),
            "multi_ready_owner": sum(any(len(set(g["owners"]) & set(r["ready_ids"])) >= 2 for g in r["waiting_groups"]) for r in self.arrival_audit),
            "decisions_with_future_arrivals": sum(r["offline_future_count"] > 0 for r in self.arrival_audit),
        }
        return result


class ArrivalFairEngine(ArrivalAuditMixin, FairEngine):
    pass


class ArrivalOneStepEngine(ArrivalAuditMixin, OneStepEngine):
    pass
