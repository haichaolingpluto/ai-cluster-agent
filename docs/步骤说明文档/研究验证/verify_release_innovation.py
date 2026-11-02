"""Analytical examples only: this does not run NS-3 or Accel-Sim.

All jobs are present at time zero. Running jobs hold disjoint GPU slots,
and release their slots after a final, non-preemptive bottleneck transfer.
The network is a unit-rate single server; all transfers are ready at zero.
Queued jobs have unit compute time, no network, and run in queue order.
In world AB their only legal placement is slots A+B. In world C it is C.
These legal-placement constraints are explicit assumptions, not trace facts.
"""

import itertools
import json
from pathlib import Path


def evaluate(order, service, blockers, count=3):
    elapsed = 0
    completions = {}
    for job in order:
        elapsed += service[job]
        completions[job] = elapsed
    start = max(completions[job] for job in blockers)
    queued = [start + index + 1 for index in range(count)]
    total = sum(completions.values()) + sum(queued)
    return {"order": "".join(order), "running_completion": completions,
            "first_queued_start": start, "queued_completion": queued,
            "sum_completion": total, "mean_completion": total / (3 + count)}


def main():
    service = {"A": 2, "B": 2, "C": 1}
    worlds = {}
    for name, blockers in (("AB", ("A", "B")), ("C", ("C",))):
        rows = [evaluate(order, service, blockers)
                for order in itertools.permutations(service)]
        optimum = min(row["sum_completion"] for row in rows)
        worlds[name] = {"rows": rows, "minimum_sum": optimum,
                        "optimal_orders": [row["order"] for row in rows
                                           if row["sum_completion"] == optimum]}
    assert worlds["AB"]["minimum_sum"] == 29
    assert set(worlds["AB"]["optimal_orders"]) == {"ABC", "BAC"}
    assert worlds["C"]["minimum_sum"] == 18
    assert set(worlds["C"]["optimal_orders"]) == {"CAB", "CBA"}
    assert not ({s[0] for s in worlds["AB"]["optimal_orders"]}
                & {s[0] for s in worlds["C"]["optimal_orders"]})

    threshold_checks = []
    for p in range(2, 7):
        for x in range(1, p):
            for n in range(1, 9):
                params = {"A": p, "B": p, "C": x}
                group_first = evaluate("ABC", params, ("A", "B"), n)
                short_first = evaluate("CAB", params, ("A", "B"), n)
                observed = group_first["sum_completion"] - short_first["sum_completion"]
                formula = 2 * (p - x) - n * x
                assert observed == formula
                threshold_checks.append({"p": p, "x": x, "n": n,
                                         "difference": observed})
    result = {"status": "analytical_example_verified_not_cosimulation",
              "worlds": worlds, "threshold_case_count": len(threshold_checks),
              "threshold_formula": "J_ABC - J_CAB = 2*(p-x) - n*x",
              "threshold_checks": threshold_checks}
    path = Path(__file__).with_name("verify_release_innovation.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"],
                      "world_AB_optimal": worlds["AB"]["optimal_orders"],
                      "world_AB_minimum": worlds["AB"]["minimum_sum"],
                      "world_C_optimal": worlds["C"]["optimal_orders"],
                      "world_C_minimum": worlds["C"]["minimum_sum"],
                      "threshold_case_count": len(threshold_checks)}, indent=2))


if __name__ == "__main__":
    main()
