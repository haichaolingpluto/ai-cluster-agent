"""Check raw samples, form additive stage tables and compare paired windows."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from ai_cluster_agent.release_cost import STAGES
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

KEYS = ("experiment", "gpu", "budget", "method", "driver", "policy")
COUNTS = ("decisions", "multi", "calls", "scores", "jobs_seen", "jobs_packed",
          "chunks_scored", "work", "hits")


def write_rows(path, rows):
    with path.open("x") as f:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def read_trials(root, name):
    folder = root/name
    meta = json.loads((folder/"verification.json").read_text())
    if name == "stages":
        check(sha(Path("scripts/check-release-cost-stages.py")) == meta["script"] and
              sha(root/"optimization/verification.json") == meta["source"], "changed stage run")
        rounds, expected = meta["rounds"], 20*4
    else:
        protocol = checked_json(folder/"protocol.json", meta["protocol"])
        check(protocol["experiment"] == name and all(sha(Path(f)) == h for f,h in
              protocol["code"].items()), "protocol mismatch")
        rounds = protocol["rounds"]
        expected = 20*len(protocol["grid"])*(6 if name == "diagnosis" else 8)
    check(sha(folder/"trials.csv") == meta["trials"], "changed measurements")
    windows, raw = defaultdict(list), {}
    with (folder/"trials.csv").open() as f:
        for row in csv.DictReader(f):
            row["experiment"] = name
            for k in row:
                if k not in ("experiment", "policy", "method", "driver", "mean_jct_us") and row[k]:
                    row[k] = int(row[k])
            key = tuple(row[k] for k in KEYS)
            windows[key, row["window"]].append(row)
            if name != "stages":
                filename = f'gpu{row["gpu"]:02}-b{row["budget"]:02}-{row["window"]:03}.json.gz'
                raw[filename, row["trial"], row["policy"], row["driver"], row["method"]] = row
            if row.get("ready") != "" and "ready" in row:
                check(sum(row[k] for k in STAGES) == row["wall_ns"], "stage sum mismatch")
    for filename, digest in meta.get("files", {}).items():
        path = folder/filename
        check(sha(path) == digest, "raw samples changed")
        with gzip.open(path) as f:
            for trial, policy, driver, method, times, detail in json.load(f):
                r = raw.pop((filename, trial, policy, driver, method))
                check(len(times) == r["decisions"] and sum(t[0] for t in times) == r["wall_ns"]
                      and sum(t[1] for t in times) == r["thread_ns"], "raw time mismatch")
                if detail:
                    check(len(detail) == len(times) and all(sum(d[7:]) == t[0]
                          for d, t in zip(detail, times)), "raw stage mismatch")
                    check(all(sum(col) == r[k] for k, col in
                          zip(STAGES, list(zip(*detail))[7:], strict=True)), "stage totals")
                    check(sum(d[5] for d in detail) == r["scores"] and
                          sum(d[6] for d in detail) == r["work"], "work mismatch")
    check(not raw and len(windows) == expected and len(windows)*rounds == meta["matched_runs"],
          "missing block")
    check(sum(r["decisions"] for g in windows.values() for r in g) == meta["matched_decisions"],
          "incomplete decisions")
    output = []
    for (key, window), group in windows.items():
        check(sorted(r["trial"] for r in group) == list(range(rounds)), "round count")
        # Take the whole median-wall trial so the measured components still add up.
        row = sorted(group, key=lambda r:r["wall_ns"])[rounds//2].copy()
        for k in (*COUNTS, "mean_jct_us"):
            check(len({r.get(k) for r in group}) == 1, "changed logical result")
        row["thread_ns"] = median(r["thread_ns"] for r in group)
        row.update({f'wall_{r["trial"]}': r["wall_ns"] for r in group})
        output.append(row)
    return output


def metrics(key, group):
    row = dict(zip(KEYS, key))
    for k in COUNTS:
        if group[0].get(k) != "" and k in group[0]:
            row[k] = sum(r[k] for r in group)
    for k, out in (("wall_ns", "wall"), ("thread_ns", "thread"), *((k,k) for k in STAGES)):
        if k in group[0] and group[0][k] != "":
            row[out+"_ms"] = sum(r[k] for r in group)/len(group)/1e6
    if "mean_jct_us" in group[0] and row["policy"] == row["driver"]:
        row["mean_jct_us"] = np.mean([float(r["mean_jct_us"]) for r in group])
    if "jobs_packed" in row:
        row["jobs_per_call"] = row["jobs_packed"]/row["calls"]
        row["chunks_per_score"] = row["chunks_scored"]/row["scores"]
        row["native_us_per_score"] = row["predict_ms"]*1000*len(group)/row["scores"]
        row["orders_us_per_multi"] = row["orders_ms"]*1000*len(group)/row["multi"]
    return row


def compare(key, base_key, group, base, weights):
    r = dict(zip(KEYS, key))
    r.update(ref_method=base_key[3], ref_driver=base_key[4], ref_policy=base_key[5])
    a, b = (np.array([x["wall_ns"] for x in block], dtype=float) for block in (group, base))
    changes = (weights@a / (weights@b) - 1)*100
    trials = [100*(sum(x[k] for x in group)/sum(x[k] for x in base) - 1)
              for k in group[0] if k.startswith("wall_") and k != "wall_ns"]
    lo, hi = np.percentile(changes, [2.5, 97.5])
    return dict(**r, change_ms=(a.mean()-b.mean())/1e6, change_pct=100*(a.mean()/b.mean()-1),
                lower_pct=lo, upper_pct=hi, faster=int(sum(a < b)), slower=int(sum(a > b)),
                min_trial_pct=min(trials), max_trial_pct=max(trials),
                max_increase_window=int((a-b).argmax()), max_increase_ms=(a-b).max()/1e6,
                thread_change_pct=100*(sum(x["thread_ns"] for x in group)/
                                       sum(x["thread_ns"] for x in base)-1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    weights = np.random.default_rng(29).multinomial(20, [1/20]*20, size=10000).astype(float)
    groups = defaultdict(list)
    names = ("diagnosis", "optimization", "stages")
    for name in names:
        for row in read_trials(root, name):
            groups[tuple(row[k] for k in KEYS)].append(row)
    for group in groups.values():
        group.sort(key=lambda r:r["window"])
        check([r["window"] for r in group] == list(range(20)), "pairing error")
    summary, contrasts, windows = [], [], []
    for key, group in sorted(groups.items()):
        name, c, b, method, driver, policy = key
        summary.append(metrics(key, group))
        windows.extend(group)
        refs = [(method, "plain", "plain")]
        if name == "diagnosis" and method == "profile" and policy == "rscs":
            refs.append((method, driver, "plain"))
        if name == "optimization":
            refs.extend((r, driver, policy) for r in ("old", "lazy", "reuse")
                        if r != method and method != "old")
        if name == "stages" and method == "packed":
            refs.append(("profile", driver, policy))
        for target in dict.fromkeys(refs):
            other = (name, c, b, *target)
            if other != key:
                check(other in groups, f"unmeasured reference: {other}")
                contrasts.append(compare(key, other, group, groups[other], weights))
    out = root/"analysis"
    out.mkdir()
    files = {n:write_rows(out/n, table) for n, table in
             (("summary.csv", summary), ("windows.csv", windows), ("contrasts.csv", contrasts))}
    write_json(out/"analysis.json", dict(files=files, script=sha(Path(__file__)), numpy=np.__version__,
               bootstrap_draws=len(weights), seed=29, sources={
                   n:sha(root/n/"verification.json") for n in names}))


if __name__ == "__main__":
    main()
