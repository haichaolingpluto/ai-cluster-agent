"""Step 30 paired windows, budget distributions and timing diagnostics."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ai_cluster_agent.release_adaptive import PRIMARY, RULES, VARIANTS
from ai_cluster_agent.release_budget import CAPACITIES
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json


def write_csv(path, rows):
    with path.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def load_csv(path, digest):
    check(sha(path) == digest, "changed table")
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            groups[int(row["gpu"]),row["variant"]].append(row)
    return {key:{k:np.array([float(r[k]) for r in sorted(rows,key=lambda r:int(r["window"]))])
                 for k in rows[0] if k!="variant"} for key,rows in groups.items()}


def tails(folder, c, hashes):
    jct, multi = defaultdict(list), defaultdict(list)
    for i in range(20):
        path = folder/f"gpu{c:02}-{i:03}.json.gz"
        check(sha(path)==hashes[path.name], "changed trace")
        with gzip.open(path) as f:
            data = json.load(f)
        for v,run in data["runs"].items():
            jct[v].extend(j["jct_us"] for j in run["jobs"])
            mask = [d[1]>1 for d in run["decisions"]]
            multi[v].extend(np.asarray(data["timing_ns"][v])[:,mask,0].ravel()/1000)
    return {v:dict(p95_jct_us=np.percentile(jct[v],95),
                   p95_multi_us=np.percentile(multi[v],95),
                   above_250us_pct=100*np.mean(np.array(multi[v])>250)) for v in VARIANTS}


def comparison(c, name, ref, data, draws):
    a,b = data[c,name],data[c,ref]
    row = dict(gpu=c,variant=name,reference=ref)
    for k,field in (("wall","wall_ms"),("jct","mean_jct_us")):
        x,y = a[field],b[field]
        change = 100*(x.mean()/y.mean()-1)
        low, high = np.percentile(100*((draws@x)/(draws@y)-1),[2.5,97.5])
        row.update({k+"_pct":change,k+"_lo":low,k+"_hi":high,k+"_faster":sum(x<y),
                    k+"_same":sum(x==y),k+"_slower":sum(x>y)})
    per_window = 100*(a["mean_jct_us"]/b["mean_jct_us"]-1)
    return dict(**row, within_1pct=bool(row["jct_pct"]<=1), over_1pct=sum(per_window>1),
                worst_window=np.argmax(per_window), worst_jct_pct=per_window.max(),
                win_both=sum((a["wall_ms"]<b["wall_ms"]) & (per_window<=1)),
                score_pct=100*(a["scores"].sum()/b["scores"].sum()-1))


def budget_stats(c, v, detail, coefficient):
    caps = detail["cap"]
    scored = detail["scores"] > 0
    measured = detail["replay_native_ns"][scored]
    predicted = detail["estimate_ns"][scored] * detail["scores"][scored]
    high = detail["unfinished"]>24
    stats = dict(gpu=c,variant=v,mean_cap=caps.mean(),mean_actual=detail["scores"].mean(),
                 **{f"cap_{k}":sum(caps==k) for k in range(2,14)},
                 mean_cap_high=caps[high].mean(),mean_cap_low=caps[~high].mean(),
                 native_estimate_us=predicted.sum()/detail["scores"].sum()/1000,
                 native_probe_us=measured.sum()/detail["scores"].sum()/1000,
                 median_abs_pct_error=np.median(100*np.abs(predicted/measured-1)))
    label = v.split("_")[1]
    if label in RULES:
        target, floor, ceiling = RULES[label]
        n = detail["unfinished"]
        proxy = np.ceil(coefficient*n*(7*n+detail["computes"])/10)
        simple = np.clip(np.floor(target*1000/proxy),floor,ceiling)
        stats.update(diff_from_mean_blocks=sum(caps!=simple), above_target_pct=100*np.mean(measured>target*1000),
                     floor_overruns=sum((detail["scores"]*detail["estimate_ns"])>target*1000))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    root = parser.parse_args().root
    folder = root/"verified"
    evidence = json.loads((folder/"verification.json").read_text())
    control = json.loads((root/"load-control/verification.json").read_text())
    check(control["traces"] == evidence["traces"], "different reference")
    manifest = checked_json(root/"primary/traces.json",evidence["traces"])
    config = checked_json(root/"primary/protocol.json",manifest["protocol"])
    data = load_csv(folder/"windows.csv",evidence["windows"])
    detail = load_csv(folder/"choices.csv",evidence["choices"])
    other = load_csv(root/"load-control/windows.csv",control["windows"])
    for sample in (*data.values(),*other.values()):
        check(np.array_equal(sample["window"],np.arange(20)), "unpaired groups")
    draws = np.random.default_rng(30).multinomial(20,[1/20]*20,size=10000).astype(float)
    summary, contrasts, budgets, load = [], [], [], []
    for c in CAPACITIES:
        tail = tails(root/"primary", c, manifest["files"])
        for v in VARIANTS:
            x = data[c,v]
            check(len(detail[c,v]["cap"])==x["selected"].sum(), "wrong cap histogram")
            stats = budget_stats(c,v,detail[c,v],config["tenth_ns"])
            budgets.append(stats)
            summary.append(dict(gpu=c,variant=v,mean_jct_us=x["mean_jct_us"].mean(),
                 mean_wait_us=x["mean_wait_us"].mean(),wall_ms=x["wall_ms"].mean(),
                 cpu_ms=x["cpu_ms"].mean(),mean_cap=stats["mean_cap"],**tail[v],
                 **{k:int(x[k].sum()) for k in ("decisions","multi_ready","calls","scores",
                                                  "high_scores","low_scores","skipped_same")}))
            if v != PRIMARY:
                contrasts.append(comparison(c,PRIMARY,v,data,draws))
            if v == PRIMARY:
                continue
            for ref in ("rscs_5","plain_13"):
                if v!=ref:
                    contrasts.append(comparison(c,v,ref,data,draws))
        for ref in ("rscs_3","rscs_5","rscs_mean_blocks"):
            load.append(dict(**comparison(c,PRIMARY,ref,other,draws),
                        adaptive_ms=other[c,PRIMARY]["wall_ms"].mean(),
                        adaptive_jct=other[c,PRIMARY]["mean_jct_us"].mean(),
                        reference_ms=other[c,ref]["wall_ms"].mean(),
                        reference_jct=other[c,ref]["mean_jct_us"].mean()))
    out = root/"analysis"
    out.mkdir()
    files = {k:write_csv(out/k,rows) for k,rows in (("summary.csv",summary),("contrasts.csv",contrasts),
             ("budgets.csv",budgets),("load-control.csv",load))}
    write_json(out/"analysis.json",dict(files=files,script=sha(Path(__file__)),numpy=np.__version__,
              bootstrap_seed=30,draws=len(draws),verification=sha(folder/"verification.json"),
              extra=sha(root/"load-control/verification.json")))


if __name__=="__main__":
    main()
