"""Step 29. Window influence and the decision workload behind each forecast."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

OLD = Path("runs/release-budget-step28/paired")


def write(path, rows):
    with path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def sensitivity(windows):
    meta = checked_json(OLD/"verification.json",
                        "548ed41c7832fac8bcfd7bdd92daf62db8b1a61f8cc4315911ed7f9c8c862ce6")
    check(sha(OLD/"windows.csv") == meta["windows_sha256"], "historical data changed")
    with (OLD/"windows.csv").open() as f:
        source = {(int(r["window"]), r["variant"][:-2]):float(r["wall_ms"])
                  for r in csv.DictReader(f) if r["gpu"] == "32" and r["pruned"] == "1"
                  and r["variant"] in ("rscs_5", "plain_5")}
    table = []
    for label, experiment, method in (("step28", None, None), ("replication", "diagnosis", "old"),
                                      ("before", "optimization", "old"),
                                      ("after", "optimization", "packed")):
        if experiment:
            source = {(int(r["window"]), r["policy"]):float(r["wall_ns"])/1e6 for r in windows
                      if r["experiment"] == experiment and r["method"] == method
                      and r["gpu"] == "32" and r["budget"] == "5"}
        totals = {mode:sum(source[i,mode] for i in range(20)) for mode in ("plain", "rscs")}
        for i in range(20):
            a, b = source[i,"rscs"], source[i,"plain"]
            table.append(dict(batch=label, window=i, rscs_ms=a, plain_ms=b, delta_ms=a-b,
                       total_delta_ms=totals["rscs"]-totals["plain"],
                       full_pct=100*(totals["rscs"]/totals["plain"]-1),
                       without_this_window_pct=100*((totals["rscs"]-a)/(totals["plain"]-b)-1)))
    return table


def load_bins(folder, windows, meta):
    # Bin by the number of observed, unfinished jobs, including those queued.
    table = []
    for i in range(20):
        path = folder/f"gpu32-b05-{i:03}.json.gz"
        check(sha(path) == meta["files"][path.name], "changed samples")
        with gzip.open(path) as f:
            samples = {(p,d,t):s for t,p,d,m,_,s in json.load(f) if m == "profile"}
        for driver in ("plain", "rscs"):
            for trial in range(11):
                x,y = (samples[p,driver,trial] for p in ("plain", "rscs"))
                check(all((a[0], a[2:4]) == (b[0], b[2:4]) for a,b in zip(x,y,strict=True)),
                      "shadow workloads differ")
            for policy in ("plain", "rscs"):
                row = next(r for r in windows if r["experiment"] == "diagnosis" and
                           r["method"] == "profile" and r["policy"] == policy and
                           r["driver"] == driver and int(r["window"]) == i)
                selected = samples[policy, driver, int(row["trial"])]
                check(sum(q[5] for q in selected) == int(row["scores"]), "missing forecast")
                for low, high in ((1,24),(25,48)):
                    group = [q for q in selected if low <= q[2] <= high]
                    scores = sum(q[5] for q in group)
                    native = sum(q[12] for q in group)/1e6
                    table.append(dict(window=i, driver=driver, policy=policy, low=low, high=high,
                               decisions=len(group), multi=sum(q[0]>1 for q in group),
                               calls=sum(q[5]>0 for q in group), scores=scores, predict_ms=native,
                               us_per_score=1000*native/scores if scores else "",
                               work=sum(q[6] for q in group)))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    out = root/"analysis"
    results = json.loads((out/"analysis.json").read_text())
    diag = checked_json(root/"diagnosis/verification.json", results["sources"]["diagnosis"])
    check(sha(out/"windows.csv") == results["files"]["windows.csv"], "changed summary")
    with (out/"windows.csv").open() as f:
        rows = list(csv.DictReader(f))
    files = {"influence.csv":write(out/"influence.csv", sensitivity(rows)),
             "load.csv":write(out/"load.csv", load_bins(root/"diagnosis", rows, diag))}
    write_json(out/"explanation.json", dict(files=files, analysis=sha(out/"analysis.json"),
                                           script=sha(Path(__file__))))
