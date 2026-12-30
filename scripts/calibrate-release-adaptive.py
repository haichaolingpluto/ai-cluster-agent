"""Calibrate native projection cost on generated states, independent of workload traces."""
import argparse
import gc
import os
import random
from pathlib import Path
from statistics import median

from ai_cluster_agent.release_budget import P
from ai_cluster_agent.release_cost import TimedProjection
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

PRIOR = Path("runs/release-budget-step28/primary")
MANIFEST = "fa097bf7e9b7e047e2d22583219c98518ba0db238d15c53f1ee0e879bc69c41d"


def fixture(n, active, chunks, seed):
    """Make a valid idle-link observation with two or more senders and blocked jobs."""
    rng = random.Random(seed)
    jobs, since, owners = {}, {}, {}
    total = 0
    for i in range(n):
        name = f"micro-{i:02}"
        phase = ("queued" if i >= active else
                 "ready" if i < 2 or i % 2 == 0 else "compute")
        if phase == "ready":
            since[name] = 0.
        slot = i if i < active else rng.randrange(active)
        placement = [2*slot, 2*slot+1]
        if i < active:
            owners.update(dict.fromkeys(placement, name))
        count = rng.randint(1, 2*chunks-1)
        total += count
        jobs[name] = dict(phase=phase, placement=placement, arrival_us=0., elapsed_us=0.,
                          remaining_bytes=count*P["chunk_bytes"]-2*rng.randrange(1, 8000),
                          predicted_compute_us=rng.uniform(35, 200),
                          predicted_post_us=rng.uniform(3, 45))
    a,b = list(since)[:2]
    return (dict(jobs=jobs, owners=owners, time_us=0.), since,
            [(), (a,), (b,), (a,b), (b,a)], total, n-len(since))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu", type=int, default=4)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    manifest = checked_json(PRIOR/"traces.json", MANIFEST)
    protocol = checked_json(PRIOR/"protocol.json", manifest["protocol"])
    library = PRIOR/"projection.so"
    check(sha(library) == protocol["library"], "changed prediction library")
    project = TimedProjection(library)
    cases = [(n, active, length) for n in range(8,49,8) for active in (2,4,8)
             for length in (2,6,10) if active < n]
    random.Random(30).shuffle(cases)
    samples = []
    gc.disable()
    try:
        for k, (n, active, length) in enumerate(cases):
            snap, since, orders, blocks, computes = fixture(n, active, length, 3000+k)
            work = n*(blocks+n+computes)
            times = []
            for t in range(24):
                project(snap, since, orders)
                if t >= 3:
                    times.append(project.end-project.start)
            samples.append(dict(n=n, active=active, blocks=blocks, computes=computes,
                                work=work, times_ns=times,
                                ns_per_unit=median(times)/(len(orders)*work)))
    finally:
        gc.enable()
    # Quantize to tenths of a nanosecond. The scheduler reads this integer only.
    coefficient = round(10*median(r["ns_per_unit"] for r in samples))
    check(coefficient > 0, "no usable calibration")
    digest = write_json(args.output, dict(tenth_ns=coefficient, synthetic_only=True, samples=samples,
                        library=protocol["library"], cpu=args.cpu, script=sha(Path(__file__))))
    print("fixtures",len(samples),"ns/unit",coefficient/10,"sha256",digest)


if __name__ == "__main__":
    main()
