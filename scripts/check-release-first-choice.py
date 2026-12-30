#!/usr/bin/env python3
"""Main scenario only. Switch to the other rule after the first differing action."""
import argparse
import gzip
import hashlib
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ai_cluster_agent.release_attribution import SOURCE, tasks, trace_manifest
from ai_cluster_agent.release_fair import FairEngine
from ai_cluster_agent.release_opportunities import audit_trace, check
from ai_cluster_agent.release_scale import PARAMETERS, sha, write_json


class FirstChoice(FairEngine):
    # FairEngine selects the first pool (release_set slot). Record which rule it holds.
    def __init__(self, jobs, first):
        super().__init__(jobs, policy="release_set", **PARAMETERS)
        self.first = first
        self.split_at = None

    def pools(self):
        pools = super().pools()
        if (self.first == "search_all") == (self.split_at is None):
            return {"release_set":pools["search_all"], "search_all":pools["release_set"]}
        return pools

    def choose(self):
        sender = super().choose()
        row = self.audit[-1]
        if row["fallback"]:
            raise RuntimeError("incomplete prediction")
        if self.split_at is None and row["pools"]:
            alt = min(row["pools"]["search_all"]["scores"], key=lambda s:s["cost"])
            if self.preferred(alt["order"]) != sender:
                self.split_at = len(self.audit)-1
        return sender


def run(item):
    (scenario, index, jobs), digest = item
    paths = {}
    for first in ("release_set","search_all"):
        engine = FirstChoice(jobs, first)
        result = engine.run()
        audit_trace(jobs, result)
        paths[first] = (engine.split_at, result)
    # Historical data is used exclusively for post-run verification and attribution.
    path = SOURCE/"primary"/f"{scenario}-{index:03}.json.gz"
    check(sha(path)==digest, "wrong history")
    with gzip.open(path) as f:
        old = json.load(f)["runs"]
    sends = {k:[e for e in v["events"] if e["event"]=="send"] for k,v in old.items()}
    g, p = "release_set","search_all"
    split = next((i for i,(x,y) in enumerate(zip(sends[g],sends[p])) if x!=y), None)
    record = dict(window=index, first_disagreement_zero_based=split)
    for first,(actual,result) in paths.items():
        check(actual == split, "wrong first disagreement")
        if split is None:
            check(result["events"]==old[first]["events"], "unexpected policy difference")
        else:
            initial = [e for e in result["events"] if e["event"]=="send"][:split+1]
            check(initial == sends[first][:split+1], "prefix changed")
        record[first+"_first_then_other_us"] = result["metrics"]["mean_jct_us"]
        record[first+"_first_event_sha256"] = hashlib.sha256(json.dumps(result["events"]).encode()).hexdigest()
        record[first+"_us"] = old[first]["metrics"]["mean_jct_us"]
    if split is not None:
        a,b = (old[k]["audit"][split] for k in (g,p))
        check(a["snapshot"]==b["snapshot"] and a["pools"]==b["pools"], "different initial state")
        record.update(time_us=a["time_us"], snapshot=a["snapshot"], pools=a["pools"],
                      senders={k:sends[k][split]["job"] for k in (g,p)})
    record["total_saved_us"] = record[p+"_us"]-record[g+"_us"]
    record["first_only_with_ordinary_rest_us"] = record[p+"_us"]-record[g+"_first_then_other_us"]
    record["first_only_with_guided_rest_us"] = record[p+"_first_then_other_us"]-record[g+"_us"]
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    files = trace_manifest()
    inputs = [(t,files[f"{t[0]}-{t[1]:03}.json.gz"]) for t in tasks() if t[0]=="w48-x1"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, inputs))
    check(len(records)==20, "wrong primary window count")
    means = {k:statistics.mean(r[k] for r in records) for k in (
        "total_saved_us","first_only_with_ordinary_rest_us","first_only_with_guided_rest_us")}
    write_json(args.output,dict(scenario="w48-x1",means=means,windows=records,code_sha256=sha(Path(__file__))))
    print(json.dumps(means, indent=2))
