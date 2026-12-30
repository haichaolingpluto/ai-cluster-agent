"""Step 27: candidate-generation ablations on step 26 development inputs only."""
from itertools import permutations
from pathlib import Path

from .release_fair import FairEngine
from .release_scale import PARAMETERS, checked_json, load_development, sha

SOURCE = Path("runs/release-scale-step26")
INPUT_SHA = "d8c80b14d4b0e27d4e1fb715507a60058bf10b007e672a3788487db70721bb7f"
TRACE_SHA = "de10a96947ac8abbcba24575871ca3f6a107054f7d184467ccaacc0543ec1acc"
CAPS = (3, 5, 13)
MODES = ("plain", "owners", "guided")
PRIOR = ("inherit", "search_all", "release_set")
VARIANTS = PRIOR + ("shortest", "rotate_left", "rotate_right") + tuple(
    f"{mode}_{cap}" for cap in CAPS for mode in MODES)


def tasks(source=SOURCE):
    if sha(source/"frozen"/"audit.json") != INPUT_SHA:
        raise ValueError("step 26 input manifest mismatch")
    yield from load_development(source/"frozen")


def trace_manifest(source=SOURCE):
    return checked_json(source/"primary"/"traces.json", TRACE_SHA)["files"]


def active_ids(snapshot):
    return sorted(i for i,s in snapshot["jobs"].items()
                  if s["phase"] in ("compute", "ready") and s["remaining_bytes"] > 0)


def ordinary_orders(active, cap):
    """No queue input. Budget depends only on fixed cap and active domain size."""
    return [()] + ([(i,) for i in active] + list(permutations(active, 2)))[:cap-1]


def fixed_pools(snapshot, cap, singles_only=False):
    """Select a subset first, then use one canonical tie order for both pools."""
    active = active_ids(snapshot)
    plain = ordinary_orders(active, cap)
    states = snapshot["jobs"]
    waiting = sorted((i for i,s in states.items() if s["phase"] == "queued"),
                     key=lambda i: (states[i]["arrival_us"], i))
    owners = {int(g): i for g,i in snapshot["owners"].items()}
    selected = {(): None}
    for q in waiting[:PARAMETERS["k"]]:
        group = {owners[g] for g in states[q]["placement"] if g in owners}
        if not 1 <= len(group) <= PARAMETERS["l"]:
            continue
        # A post-compute owner cannot send again. Drop its inert position.
        senders = sorted(group.intersection(active))
        if senders:
            selected.update(dict.fromkeys(permutations(senders, 1 if singles_only else len(senders))))
    selected.update(dict.fromkeys(plain))
    guided = sorted(list(selected)[:len(plain)], key=lambda order: (len(order), order))
    return {"release_set": guided, "search_all": plain}


def rotate_orders(orders, active, direction):
    """Placebo: change only candidate labels. Actual leases and scoring stay intact."""
    rotated = active[direction:] + active[:direction]
    remap = dict(zip(active, rotated))
    return [tuple(remap.get(i,i) for i in order) for order in orders]


class AttributionEngine(FairEngine):
    """Reuse the unchanged selection, fallback, prediction and execution semantics.

    Each cache belongs to one immutable window. Only predictions for an identical
    observable state/order are shared. No realized outcomes or pending jobs enter it.
    """
    def __init__(self, jobs, variant, cache):
        if variant not in VARIANTS:
            raise ValueError("unsupported ablation")
        self.variant, self.cache = variant, cache
        # FairEngine names the two diagnostic pools release_set and search_all.
        # The outer variant name identifies their actual candidate generation.
        policy = variant if variant in PRIOR + ("shortest",) else (
            "search_all" if variant.startswith("plain_") else "release_set")
        super().__init__(jobs, policy=policy, **PARAMETERS)

    def pools(self):
        if self.variant in PRIOR or self.variant.startswith("rotate_"):
            pools = super().pools()
            if self.variant.startswith("rotate_"):
                pools["release_set"] = rotate_orders(pools["release_set"], active_ids(self.snapshot()),
                                                      1 if self.variant == "rotate_left" else -1)
            return pools
        mode, cap = self.variant.split("_")
        return fixed_pools(self.snapshot(), int(cap), singles_only=mode == "owners")

    def choose(self):
        self.cache_key = None
        return super().choose()

    def rollout(self, order):
        if self.cache is None:
            return super().rollout(order)
        if self.cache_key is None:
            # Within one window each ID has immutable placement, input bytes and predictions.
            # Include readiness since it controls aging. Preserve state iteration order.
            self.cache_key = (self.now, tuple(sorted(self.owners.items())), tuple(
                (i, s["phase"], s["remaining"], s.get("phase_start"), s.get("ready"))
                for i,s in self.states.items() if s["phase"] != "done"))
        key = (self.cache_key, order)
        if key in self.cache:
            cost, events = self.cache[key]
            self.rollout_attempts += 1
            self.candidate_evaluations += 1
            self.rollout_events += events
            return cost
        start = self.rollout_events
        cost = super().rollout(order)
        self.cache[key] = (cost, self.rollout_events-start)
        return cost


def run_variant(jobs, variant, cache):
    result = AttributionEngine(jobs, variant, cache).run()
    if result["metrics"]["fallback_decisions"]:
        raise RuntimeError("incomplete prediction in diagnostic pool")
    for key in ("host_decision_ns", "max_host_decision_ns"):
        del result["metrics"][key]
    for row in result["audit"]:
        del row["host_decision_ns"]
    return result
