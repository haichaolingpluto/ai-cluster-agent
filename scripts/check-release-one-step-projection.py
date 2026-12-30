#!/usr/bin/env python3
"""Seeded synthetic parity check against step23's separate predicted clone.

This checks projection mechanics with staggered arrivals/zero phases/aging,
not policy performance or generalization. No production data is read.
"""
import hashlib
import json
import math
import random
from pathlib import Path

from ai_cluster_agent.release_search import Job
from ai_cluster_agent.release_one_step import OneStepEngine, projected_engine
from ai_cluster_agent.release_diagnostics import offline_cost


def main():
    checks = 0

    class Check(OneStepEngine):
        def choose(self):
            nonlocal checks
            observed = self.observation()
            for action in self.ready():
                for reference in ("shortest", "inherit"):
                    projected = projected_engine(observed, reference=reference, first_action=action,
                        capacity=self.capacity, bandwidth=self.bandwidth, chunk_bytes=self.chunk_bytes,
                        latency=self.latency, max_wait=self.max_wait, event_budget=200000)
                    projected.execute()
                    score = sum(s["finish"]-self.now for s in projected.states.values())
                    expected = offline_cost(self, policy=reference, first=action)
                    assert math.isclose(score, expected, abs_tol=1e-8), (score, expected, observed)
                    checks += 1
            return super().choose()

    rng = random.Random(2401)
    for _ in range(20):
        jobs = []
        for i, placement in enumerate(((0,1), (2,3), (4,5), (0,1,2,3), (2,3), (0,1,4,5))):
            compute, post = rng.randrange(0,31), rng.randrange(0,12)
            jobs.append(Job(str(i), 0 if i < 3 else rng.randrange(0,21), placement, compute, post,
                            rng.randrange(1,501), compute*rng.uniform(.5,1.5), post*rng.uniform(.5,1.5)))
        result = Check(jobs, capacity=6, bandwidth=100, chunk_bytes=100, latency=.5,
                       max_wait=3, continuation="inherit").run()
        assert result["metrics"]["completed"] == 6
    paths = (Path(__file__), Path("src/ai_cluster_agent/release_one_step.py"),
             Path("src/ai_cluster_agent/release_diagnostics.py"), Path("src/ai_cluster_agent/release_search.py"))
    print(json.dumps({"checks_passed": True, "seed": 2401, "independent_projection_checks": checks,
                      "synthetic_fixture_runs": 20, "completed_jobs": 120,
                      "scope": "same event engine but independently constructed predicted clone; mechanics check only",
                      "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}, indent=2))


if __name__ == "__main__":
    main()
