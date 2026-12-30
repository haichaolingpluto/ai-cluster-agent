"""Paired, window-level estimates. Never pool timers across experiments."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ai_cluster_agent.release_benefit import PRIMARY, VARIANTS
from ai_cluster_agent.release_budget import CAPACITIES
from ai_cluster_agent.release_guard import GUARD
from ai_cluster_agent.release_opportunities import check
from ai_cluster_agent.release_scale import checked_json, sha, write_json


def save(path, rows):
    with path.open("x") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    return sha(path)


def groups(folder, evidence, variants):
    path = folder/"windows.csv"
    check(sha(path)==evidence["windows"],"window digest mismatch")
    matrix = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            matrix[int(row["gpu"]),row["variant"]].append(row)
    check(set(matrix)=={(c,v) for c in CAPACITIES for v in variants},"policy grid")
    for rows in matrix.values():
        rows.sort(key=lambda r:int(r["window"]))
        check([int(r["window"]) for r in rows]==list(range(20)),"unpaired windows")
    return matrix


def values(rows, name):
    return np.array([float(r[name]) for r in rows])


def contrast(batch, gpu, v, b, matrix, weights):
    a,r = matrix[gpu,v],matrix[gpu,b]
    row = dict(batch=batch,gpu=gpu,variant=v,reference=b)
    for field,name in (("wall_ms","wall"),("mean_jct_us","jct"),("cpu_ms","cpu"),
                       ("mean_wait_us","wait"),("scores","scores")):
        x,y = values(a,field),values(r,field)
        row[name+"_pct"] = 100*(x.mean()/y.mean()-1)
        if name in ("wall","jct"):
            boot = 100*((weights@x)/(weights@y)-1)
            row[name+"_lo"],row[name+"_hi"] = np.percentile(boot,[2.5,97.5])
            row[name+"_better"] = int((x<y).sum())
            row[name+"_equal"] = int((x==y).sum())
            row[name+"_worse"] = int((x>y).sum())
            if name=="wall":
                saved = x<y
            else:
                row["both_better"] = int((saved & (x<y)).sum())
                row["over_1pct"] = int((x>1.01*y).sum())
                row["worst_window"] = int(np.argmax(x/y))
                row["worst_pct"] = 100*(max(x/y)-1)
    row["both_lower_means"] = int(row["wall_pct"]<0 and row["jct_pct"]<0)
    return row


def raw_stats(folder, files, gpu, variants, guard):
    # Guard files contain only the new trajectory. Other trajectories were
    # matched exactly to the primary, including all decision masks.
    jct, tail = defaultdict(list),defaultdict(list)
    for i in range(20):
        name = f"gpu{gpu:02}-{i:03}.json.gz"
        check(sha(folder/name)==files[name],"trace digest mismatch")
        with gzip.open(folder/name) as f:
            data = json.load(f)
        if guard:
            with gzip.open(folder.parent/"primary"/name) as f:
                runs = json.load(f)["runs"]
            runs[GUARD] = data["run"]
        else:
            runs = data["runs"]
        for v in variants:
            jct[v].extend(x["jct_us"] for x in runs[v]["jobs"])
            mask = [d[1]>1 for d in runs[v]["decisions"]]
            tail[v].extend(np.array(data["timing_ns"][v])[:,mask,0].ravel()/1000)
    return jct,tail


def diagnostics(path):
    counts = defaultdict(lambda:dict(decisions=0,different=0,shadow_scores=0,actual_scores=0))
    with path.open() as f:
        for row in csv.DictReader(f):
            reason = row["reason"]
            if reason=="scored":
                reason = "shortened" if int(row["scores"])<int(row["pool"]) else "full"
            block = counts[int(row["gpu"]),reason]
            block["decisions"] += 1
            block["different"] += int(row["different"])
            block["shadow_scores"] += int(row["shadow_scores"])
            block["actual_scores"] += int(row["scores"])
    return [dict(gpu=c,reason=reason,**r,saved=r["shadow_scores"]-r["actual_scores"])
            for (c,reason),r in sorted(counts.items())]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    args = p.parse_args()
    root = args.root
    out = root/"analysis"
    main_meta = json.loads((root/"verified/verification.json").read_text())
    guard_meta = json.loads((root/"guard/verification.json").read_text())
    primary = checked_json(root/"primary/traces.json",main_meta["traces"])
    guard = checked_json(root/"guard/protocol.json",guard_meta["protocol"])
    check(guard["primary"]==main_meta["traces"] and guard["exploratory"],"wrong batch")
    choices = root/"verified/choices.csv"
    check(sha(choices)==main_meta["choices"],"choice digest mismatch")
    weights = np.random.default_rng(31).multinomial(20,[.05]*20,size=10000).astype(float)
    summary, comparisons = [],[]
    for batch,source,evidence,variants,focus,files in (
            ("primary","verified",main_meta,VARIANTS,PRIMARY,primary["files"]),
            ("guard","guard",guard_meta,guard["variants"],GUARD,guard_meta["files"])):
        matrix = groups(root/source,evidence,variants)
        for c in CAPACITIES:
            jct,tail = raw_stats(root/batch,files,c,variants,batch=="guard")
            for v in variants:
                rows = matrix[c,v]
                means = {k:values(rows,k).mean() for k in ("mean_jct_us","mean_wait_us","wall_ms","cpu_ms")}
                check(len(jct[v])==960 and abs(np.mean(jct[v])-means["mean_jct_us"])<1e-8,"JCT mismatch")
                summary.append(dict(batch=batch,gpu=c,variant=v,**means,p95_jct_us=np.percentile(jct[v],95),
                    p95_multi_wall_us=np.percentile(tail[v],95),scores=int(sum(values(rows,"scores"))),
                    **{k:int(sum(values(rows,k))) if k in rows[0] else "" for k in
                       ("multi_ready","continued","no_gain","shortened","shadow_changes","guarded","guard_switch")}))
                if v!=focus:
                    comparisons.append(contrast(batch,c,focus,v,matrix,weights))
            if batch=="primary":
                for v,b in (("rscs_carry","rscs_adaptive"),("rscs_value","rscs_adaptive"),
                            ("rscs_nocost","rscs_adaptive"),("plain_carry","plain_adaptive"),
                            ("rscs_carry","plain_carry"),("rscs_carry","rscs_3"),("rscs_carry","rscs_5")):
                    comparisons.append(contrast(batch,c,v,b,matrix,weights))
    out.mkdir()
    files = {n:save(out/n,rows) for n,rows in (("summary.csv",summary),("contrasts.csv",comparisons),
                                               ("changes.csv",diagnostics(choices)))}
    write_json(out/"analysis.json",dict(seed=31,resamples=10000,unit="paired windows",
               files=files,script=sha(Path(__file__)),numpy=np.__version__,
               inputs={s:sha(root/s/"verification.json") for s in ("verified","guard")}))
    print(len(summary),"summaries",len(comparisons),"paired contrasts")


if __name__=="__main__":
    main()
