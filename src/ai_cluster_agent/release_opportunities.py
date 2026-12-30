"""Offline counts and trace replay for the scale experiment. No scheduler callbacks."""
import math
from collections import Counter

from .release_scale import PARAMETERS as P


def check(condition, message):
    if not condition:
        raise ValueError(message)


def decision_counts(row, sender, ready_since):
    """Distinguish readiness, joint blocking and different *first* actions after truncation."""
    snap = row["snapshot"]
    states = snap["jobs"]
    owners = {int(g): owner for g, owner in snap["owners"].items()}
    ready = set(ready_since)
    waiting = sorted((i for i,s in states.items() if s["phase"] == "queued"),
                     key=lambda i: (states[i]["arrival_us"], i))
    groups = [{owners[g] for g in states[q]["placement"] if g in owners} for q in waiting]
    check(sender in ready and all(groups), "unready sender or feasible job left waiting")
    short = lambda ids: min(ids, key=lambda i: (states[i]["remaining_bytes"], i))
    base = short(ready)
    inherit = next((short(group & ready) for group in groups if group & ready), base)
    overdue = [i for i in ready if snap["time_us"] - ready_since[i] >= P["max_wait"]]
    check(row["aged"] == bool(overdue), "aging mismatch")
    if overdue:
        base = inherit = min(overdue, key=lambda i: (ready_since[i], i))
    counts = Counter(decisions=1, multi_ready=int(len(ready) > 1),
                     joint_ready=int(any(len(group & ready) >= 2 for group in groups)),
                     aged=int(row["aged"]), fallbacks=int(bool(row["fallback"])))
    if row["policy"] == "inherit":
        check(sender == inherit, "inherit mismatch")
        return counts
    counts["different_from_inherit"] = int(sender != inherit)
    if not row["pools"] or row["fallback"]:
        check(sender == base, "wrong default action")
        return counts
    pools = row["pools"]
    check(not overdue and len(ready) >= 2 and
          pools["release_set"]["attempts"] == pools["search_all"]["attempts"], "search mismatch")
    pool = pools[row["policy"]]
    scores = pool["scores"]
    check(1 < len(scores) == pool["attempts"] <= P["rollout_budget"]
          and not scores[0]["order"] and all(math.isfinite(s["cost"]) for s in scores),
          "invalid candidate scores")

    def action(score):
        return next((i for i in score["order"] if i in ready), base)

    check(action(min(scores, key=lambda s: s["cost"])) == sender, "wrong chosen action")
    candidates = {action(s) for s in scores}
    counts["different_actions"] = int(len(candidates) > 1)
    counts["joint_actions"] = int(any(len(g) == 2 and g <= candidates for g in groups[:P["k"]]))
    return counts


def audit_trace(jobs, result, decision_check=decision_counts):
    """Replay admissions, bytes, dependency times and every observed action independently."""
    inputs = {j.id: j for j in jobs}
    remaining = {i: j.payload_bytes for i,j in inputs.items()}
    check([j["id"] for j in result["jobs"]] == list(inputs), "job order mismatch")
    owners, phases, start, ready, post, finish = {}, {}, {}, {}, {}, {}
    counts, choices, competitive_groups = Counter(), result["audit"], set()
    link, previous = None, 0
    for event in result["events"]:
        t, i, kind = event["time_us"], event["job"], event["event"]
        j = inputs[i]
        check(previous <= t and j.arrival_us <= t, "event time mismatch")
        previous = t
        if kind == "arrive":
            check(t == j.arrival_us and i not in phases and i not in finish, "invalid arrival")
            phases[i] = "queued"
        elif kind == "admit":
            check(phases[i] == "queued" and list(j.placement) == event["placement"]
                  and not set(j.placement).intersection(owners), "GPU overlap or placement change")
            owners.update(dict.fromkeys(j.placement, i))
            start[i], phases[i] = t, "compute"
        elif kind == "compute_done":
            check(phases[i] == "compute" and t == start[i] + j.compute_us, "compute mismatch")
            phases[i], ready[i] = "ready", t
        elif kind == "send":
            check(link is None and phases[i] == "ready" and all(owners[g] == i for g in j.placement),
                  "link overlap or illegal send")
            row = choices[counts["decisions"]]
            snap = row["snapshot"]
            check(t == row["time_us"] == snap["time_us"] and row["policy"] == result["policy"]
                  and {int(g): v for g,v in snap["owners"].items()} == owners, "snapshot mismatch")
            check(set(snap["jobs"]) == set(phases) == {k for k,x in inputs.items()
                  if x.arrival_us <= t and k not in finish}, "future or missing job")
            for k,s in snap["jobs"].items():
                x = inputs[k]
                check(s == dict(arrival_us=x.arrival_us, placement=list(x.placement), phase=phases[k],
                                remaining_bytes=remaining[k], predicted_compute_us=x.predicted_compute_us,
                                predicted_post_us=x.predicted_post_us, elapsed_us=t-post.get(k, start.get(k,t))),
                      "invalid observation or future field")
            if not counts["decisions"]:
                counts["arrived_by_first_send"] = sum(x.arrival_us <= t for x in jobs)
            c = decision_check(row, i, ready)
            counts.update(c)
            if c["multi_ready"]:
                competitive_groups.add(tuple(sorted(ready)))
            amount = min(P["chunk_bytes"], remaining[i])
            check(event["bytes"] == amount > 0, "wrong chunk length")
            link = (i, amount, t + P["latency"] + amount / P["bandwidth"])
            phases[i] = "sending"
            del ready[i]
        elif kind == "receive":
            check(link == (i, event["bytes"], t), "unmatched receive")
            link = None
            remaining[i] -= event["bytes"]
            if remaining[i]:
                phases[i], ready[i] = "ready", t
            else:
                phases[i], post[i] = "post", t
        elif kind == "release":
            check(phases[i] == "post" and not remaining[i] and t == post[i]+j.post_us, "early release")
            for g in j.placement:
                check(owners.pop(g) == i, "wrong GPU owner")
            finish[i] = t
            del phases[i]
        else:
            raise ValueError("unknown event type")
    check(len(finish) == len(jobs) and not owners and not phases and link is None
          and len(choices) == counts["decisions"] == result["metrics"]["decisions"], "incomplete trace")
    for job in result["jobs"]:
        i = job["id"]
        check(start[i] == job["start_us"] and finish[i] == job["finish_us"]
              and job["jct_us"] == finish[i]-inputs[i].arrival_us, "wrong result")
    counts["unique_ready_groups"] = len(competitive_groups)
    return counts
