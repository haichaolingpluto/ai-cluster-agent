"""Replay, re-score and compare the old decision rule on the new policy's own states."""
import argparse
import csv
import gzip
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from ai_cluster_agent.release_adaptive import CALIBRATION_SHA
from ai_cluster_agent.release_benefit import CONTROLS, DESIGN, PRIMARY, VARIANTS, controller
from ai_cluster_agent.release_budget import P, Projection, candidates, inputs
from ai_cluster_agent.release_opportunities import audit_trace, check
from ai_cluster_agent.release_scale import checked_json, sha, write_json

LIB = Path("runs/release-budget-step28/primary/projection.so")
PREVIOUS = Path("runs/release-adaptive-step30")


def reference_gain(jobs, order, chosen, base):
    """Compute last-release times in the two hypothetical sequences separately."""
    def wire(i):
        size = jobs[i]["remaining_bytes"]
        return size/P["bandwidth"] + P["latency"]*(-(-size//P["chunk_bytes"]))

    def release(i, first):
        s = jobs[i]
        post = s["predicted_post_us"]
        if s["phase"] == "post":
            return max(0.,post-s["elapsed_us"])
        if i == chosen:
            return (wire(base) if first==base else 0.) + (wire(i)+post)
        if i == base:
            return (wire(chosen) if first==chosen else 0.) + wire(i)+post
        compute = max(0.,s["predicted_compute_us"]-s["elapsed_us"]) if s["phase"]=="compute" else 0.
        return compute+wire(i)+post

    before = max(release(i,base) for i in order)
    after = max(release(i,chosen) for i in order)
    return max(0.,before-after)


class CheckDecision:
    def __init__(self, native, coefficient):
        self.native = native
        self.coefficient = coefficient
        self.previous = None
        self.details = []

    def __call__(self, row, sender, ready):
        variant, snap = row["policy"],row["snapshot"]
        jobs = snap["jobs"]
        check(row["since"] == ready and list(jobs)==sorted(jobs,key=lambda j:
              (jobs[j]["arrival_us"],j)), "readiness or row order")
        check(all(any(g in snap["owners"] for g in j["placement"]) for j in jobs.values()
                  if j["phase"]=="queued"), "admissible job left waiting")
        mode, kind = variant.split("_")
        screen, carry, cost = DESIGN.get(variant,(False,False,kind=="adaptive"))
        older, self.previous = self.previous, None
        base = min(ready,key=lambda j:(jobs[j]["remaining_bytes"],j))
        aged = [j for j in ready if snap["time_us"]-ready[j]>=P["max_wait"]]
        signature = (frozenset(ready),snap["owners"],tuple(jobs),base)
        counts = Counter(decisions=1, multi_ready=int(len(ready)>1), calls=0, scores=0,
                         continued=0, no_gain=0, shortened=0, switched=0, screened=0,
                         high_scores=0, low_scores=0, shadow_changes=0, skipped_same=0)
        orders, scores, record = (), (), None
        reason, expected, pool, gain, pivot, changed = "single",base,[],None,None,None
        if aged:
            reason, expected = "aged", min(aged,key=lambda j:(ready[j],j))
        elif len(ready)>1:
            n = len(jobs)
            blocks = sum(-(-s["remaining_bytes"]//P["chunk_bytes"]) for s in jobs.values())
            computes = n - sum(s["phase"] in ("ready","post") for s in jobs.values())
            unit = (self.coefficient*n*(blocks+n+computes)+9)//10
            cap = max([3]+[b for b in (4,5) if unit*b <= 100000])
            limit = cap if cost else int(kind) if kind.isdigit() else 5
            pool = candidates(snap,mode,limit)
            actions = [next((j for j in order if j in ready),base) for order in pool]
            if carry and older and older[0] == signature:
                reason, expected = "continue",older[1]
                counts["continued"] += 1
            else:
                if cost:
                    record = (n,blocks,computes,unit,cap)
                elif variant in DESIGN:
                    record = (None,None,None,None,5)
                orders = pool
                if len(set(actions))==1:
                    reason = "empty" if len(pool)==1 else "same"
                    counts["skipped_same"] += int(reason=="same")
                else:
                    if screen:
                        gains = [0. if a==base else reference_gain(jobs,o,a,base)
                                 for o,a in zip(pool,actions)]
                        gain = max(gains)
                        pivot = gains.index(gain)
                        quantum = P["latency"] + P["chunk_bytes"]/P["bandwidth"]
                        budget = max(pivot+1,int(len(pool)*min(1.,gain/quantum))) if gain else 0
                        record += (len(pool),gain,pivot,budget)
                        orders = pool[:budget] if budget else ()
                        counts["screened"] += 1
                        counts["shortened"] += int(0<budget<len(pool))
                    if not orders:
                        reason = "no_gain"
                        counts["no_gain"] += 1
                    else:
                        scores = self.native(snap,ready,orders)
                        expected = actions[min(range(len(scores)),key=scores.__getitem__)]
                        reason = "scored"
                        if carry:
                            self.previous = (signature,expected)
            if variant == PRIMARY:
                # Offline only. These recommendations never control the simulation.
                shadow = base
                shadow_count = 0
                if len(set(actions)) > 1:
                    full = scores if len(scores)==len(pool) else self.native(snap,ready,pool)
                    shadow = actions[min(range(len(full)),key=full.__getitem__)]
                    shadow_count = len(full)
                changed = int(shadow != expected)
                counts["shadow_changes"] += changed
                self.details.append((row["ordinal"],n,blocks,unit,cap,len(pool),gain,pivot,
                                     reason,len(scores),shadow_count,changed))
        check(record == row["record"], f"wrong budget or benefit {variant} {record} {row['record']}")
        check(list(orders)==list(row["orders"]) and list(scores)==list(row["costs"]),
              "wrong candidate list or projection")
        check(reason==row["reason"] and expected==sender, "selection mismatch")
        counts.update(calls=int(bool(scores)),scores=len(scores),switched=int(sender!=base),
                      high_scores=len(scores) if len(jobs)>24 else 0,
                      low_scores=len(scores) if len(jobs)<=24 else 0)
        return counts


def run(item):
    folder,c,i,jobs,digest,old_hash,coefficient,rounds = item
    path = folder/f"gpu{c:02}-{i:03}.json.gz"
    old = PREVIOUS/"primary"/path.name
    check(sha(path)==digest and sha(old)==old_hash,"changed evidence")
    with gzip.open(path) as f:
        data = json.load(f)
    with gzip.open(old) as f:
        previous = json.load(f)["runs"]
    check(data["gpu"]==c and data["window"]==i and len(data["schedule"])==rounds and
          all(sorted(x)==sorted(VARIANTS) for x in data["schedule"]),"trial grid")
    totals, rows, details = Counter(),[],[]
    native = Projection(LIB)
    for v in reversed(VARIANTS):
        engine = controller(jobs,c,v,native,coefficient)
        engine.capture = True
        fresh = engine.run()
        audit = fresh.pop("audit")
        check(json.loads(json.dumps(fresh))==data["runs"][v],"changed replay")
        if v in CONTROLS:
            check(data["runs"][v]==previous[v],"previous control changed")
            totals["history"] += 1
        for k,(row,record) in enumerate(zip(audit,fresh.get("budgets",[None]*len(audit)),strict=True)):
            row.update(record=record,ordinal=k)
        audit_choice = CheckDecision(native,coefficient)
        a = audit_trace(jobs,dict(fresh,audit=audit),audit_choice)
        check(a["scores"]==fresh["metrics"]["candidate_evaluations"],"score count")
        times = data["timing_ns"][v]
        check(len(times)==rounds and all(len(t)==len(audit) and all(x>0 and y>0 for x,y in t)
              for t in times),"timing")
        wall, cpu = [[sum(x[k] for x in t)/1e6 for t in times] for k in (0,1)]
        rows.append(dict(gpu=c,window=i,variant=v,cpu=data["cpu"],**a,
                         mean_jct_us=fresh["metrics"]["mean_jct_us"],
                         mean_wait_us=fresh["metrics"]["mean_waiting_us"],
                         wall_ms=median(wall),cpu_ms=median(cpu),
                         **{f"wall_ms_{k}":x for k,x in enumerate(wall)}))
        totals.update(windows=1,decisions=len(audit),scores=a["scores"],completions=len(jobs))
        details.extend((c,i,*d) for d in audit_choice.details)
    return rows, details, totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    folder,out = args.input,args.output
    meta = json.loads((folder/"traces.json").read_text())
    p = checked_json(folder/"protocol.json",meta["protocol"])
    old = checked_json(PREVIOUS/"primary/traces.json",p["previous"])
    cal = checked_json(PREVIOUS/"calibration.json",CALIBRATION_SHA)
    check(p["variants"]==list(VARIANTS) and p["primary"]==PRIMARY and
          p["design"]=={k:list(v) for k,v in DESIGN.items()} and p["split"]=="development" and
          cal["tenth_ns"]==p["tenth_ns"] and cal["library"]==sha(LIB) and
          all(sha(Path(f))==d for f,d in p["code"].items()),"protocol changed")
    work = []
    for c,i,jobs in inputs():
        name=f"gpu{c:02}-{i:03}.json.gz"
        work.append((folder,c,i,jobs,meta["files"][name],old["files"][name],p["tenth_ns"],p["rounds"]))
    out.mkdir(parents=True)
    totals, rows = Counter(),[]
    with (out/"choices.csv").open("x") as f, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.writer(f)
        writer.writerow(("gpu","window","ordinal","unfinished","blocks","estimate_ns","cost_cap",
                         "pool","gain_us","best_index","reason","scores","shadow_scores","different"))
        for k,(block,detail,counts) in enumerate(pool.map(run,work)):
            totals.update(counts)
            rows.extend(block)
            writer.writerows(detail)
            print(k+1,counts,flush=True)
    check(len(rows)==60*len(VARIANTS) and totals["history"]==60*len(CONTROLS),"missing rows")
    with (out/"windows.csv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"verification.json",dict(totals=totals,windows=sha(out/"windows.csv"),
               choices=sha(out/"choices.csv"),traces=sha(folder/"traces.json"),
               verifier=sha(Path(__file__)),event_audit=sha(Path("src/ai_cluster_agent/release_opportunities.py"))))


if __name__=="__main__":
    main()
