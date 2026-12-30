"""Window-paired analysis. Do not use host timings to drive simulated time."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ai_cluster_agent.release_budget import BUDGETS, CAPACITIES, REPEATS, TOLERANCES, VARIANTS
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json


def csv_file(path, rows):
    with path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def load(folder, paired=False):
    verification = json.loads((folder/"verification.json").read_text())
    check(sha(folder/"windows.csv") == verification["windows_sha256"], "table changed")
    groups = defaultdict(dict)
    with (folder/"windows.csv").open() as stream:
        for row in csv.DictReader(stream):
            v = row.pop("variant")
            if paired and row.pop("pruned") == "1":
                v = "skip_" + v
            group = groups[int(row["gpu"]), v]
            index = int(row["window"])
            check(index not in group, "duplicate window")
            group[index] = row
    result = {}
    for key, group in groups.items():
        check(sorted(group) == list(range(20)), "incomplete pairing")
        result[key] = {f: np.array([float(group[i][f]) for i in range(20)]) for f in group[0]}
    return result


def tails(folder, cap, manifest):
    values = defaultdict(list)
    for i in range(20):
        path = folder/f"gpu{cap:02}-{i:03}.json.gz"
        check(sha(path) == manifest[path.name], "changed trace")
        with gzip.open(path) as stream:
            data = json.load(stream)
        for v in VARIANTS:
            multi = np.array([d[1] > 1 for d in data["runs"][v]["decisions"]])
            times = np.array(data["timing_wall_cpu_ns"][v])[:, :, 0] / 1000
            values[v, "all"].append(times.ravel())
            values[v, "multi"].append(times[:, multi].ravel())
            values[v, "jct"].extend(x["jct_us"] for x in data["runs"][v]["jobs"])
    result = {}
    for v in VARIANTS:
        all_times, multi = (np.concatenate(values[v, k]) for k in ("all", "multi"))
        result[v] = dict(p95_jct_us=np.percentile(values[v, "jct"], 95),
                         p95_decision_us=np.percentile(all_times, 95),
                         p50_multi_us=np.percentile(multi, 50), p95_multi_us=np.percentile(multi, 95),
                         **{f"multi_above_{t}us_pct": 100*np.mean(multi > t) for t in (250, 500, 1000)})
    return result


def difference(candidate, baseline):
    return (candidate.mean() / baseline.mean() - 1) * 100


def contrast(c, variant, ref, a, b, weights):
    x, y = a["mean_jct_us"], b["mean_jct_us"]
    delta = difference(x, y)
    sample = (weights @ x / (weights @ y) - 1) * 100
    low, high = np.percentile(sample, [2.5, 97.5])
    per_window = (x/y - 1) * 100
    speed = [-difference(a[f"wall_ms_{k}"], b[f"wall_ms_{k}"]) for k in range(1, REPEATS + 1)]
    return dict(gpu=c, variant=variant, reference=ref, jct_change_pct=delta,
                jct_low_pct=low, jct_high_pct=high, wins=sum(x < y), ties=sum(x == y),
                losses=sum(x > y), over_1pct=sum(per_window > 1), worst_window=per_window.argmax(),
                worst_change_pct=per_window.max(),
                wall_saving_pct=-difference(a["wall_ms"], b["wall_ms"]),
                cpu_saving_pct=-difference(a["cpu_ms"], b["cpu_ms"]),
                wall_wins=sum(a["wall_ms"] < b["wall_ms"]),
                trial_min_saving_pct=min(speed), trial_max_saving_pct=max(speed),
                **{f"within_{t:g}pct": bool(delta <= t) for t in TOLERANCES})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.input, args.output
    primary = load(root/"verified")
    paired = load(root/"paired", True)
    v1, v2 = [json.loads((root/name/"verification.json").read_text()) for name in ("verified", "paired")]
    check(v1["traces_sha256"] == v2["trace"], "different input data")
    manifest = checked_json(root/"primary/traces.json", v2["trace"])["files"]
    weights = np.random.default_rng(28).multinomial(20, [1/20]*20, size=10000).astype(float)
    summary, contrasts, matched = [], [], []
    for c in CAPACITIES:
        distribution = tails(root/"primary", c, manifest)
        for v in VARIANTS:
            a = primary[c, v]
            refs = ["plain_13", "rscs_13", "shortest", "inherit"]
            if "_" in v:
                budget = v.split("_")[1]
                refs.extend([f"plain_{budget}", f"rscs_{budget}", f"reverse_{budget}"])
            for ref in dict.fromkeys(refs):
                contrasts.append(contrast(c, v, ref, a, primary[c, ref], weights))
            summary.append(dict(gpu=c, variant=v, mean_jct_us=a["mean_jct_us"].mean(),
                mean_wait_us=a["mean_wait_us"].mean(), wall_ms_per_window=a["wall_ms"].mean(),
                cpu_ms_per_window=a["cpu_ms"].mean(), peak_gpu=int(a["peak_gpu"].max()),
                multi_pct=100*a["multi_ready"].sum()/a["decisions"].sum(),
                **{k: int(a[k].sum()) for k in ("decisions", "multi_ready", "scored",
                                                "evaluations", "skipped_same", "baseline_only", "aged")},
                **distribution[v]))
        for budget in BUDGETS:
            for mode in ("rscs", "plain"):
                v = f"{mode}_{budget}"
                a = paired[c, "skip_" + v]
                check(np.array_equal(a["mean_jct_us"], primary[c, v]["mean_jct_us"]), "JCT changed")
                for ref in dict.fromkeys((v, f"skip_plain_{budget}", "skip_plain_13", "skip_rscs_13")):
                    b = paired[c, ref]
                    matched.append(dict(**contrast(c, "skip_" + v, ref, a, b, weights),
                        evaluations=int(a["evaluations"].sum()), ref_evaluations=int(b["evaluations"].sum()),
                        wall_ms_per_window=a["wall_ms"].mean(), ref_wall_ms_per_window=b["wall_ms"].mean()))
    out.mkdir(parents=True)
    files = {name:csv_file(out/name, rows) for name, rows in (
        ("summary.csv", summary), ("contrasts.csv", contrasts), ("paired.csv", matched))}
    write_json(out/"analysis.json", dict(files=files, script=sha(Path(__file__)),
               numpy=np.__version__, seed=28, draws=len(weights), reference="plain_13",
               trace=v2["trace"], primary=v1["windows_sha256"], paired=v2["windows_sha256"]))


if __name__ == "__main__":
    main()
