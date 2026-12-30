"""Offline one-chunk interventions. Run only after the primary benchmark."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from importlib import import_module
from pathlib import Path

from ai_cluster_agent.release_benefit import Benefit, PRIMARY
from ai_cluster_agent.release_budget import Projection, candidates, inputs, action
from ai_cluster_agent.release_opportunities import audit_trace, check
from ai_cluster_agent.release_scale import sha, checked_json, write_json

verify = import_module("verify-release-benefit")


class OneChange(Benefit):
    def decide(self):
        result = super().decide()
        if len(self.decisions)!=self.target:
            return result
        base_sender, since, reason, orders, costs = result
        check(reason==self.reason and self.last_send is None and not orders and not costs,"not a skip")
        snap = self.snapshot()
        base = self.base(since)
        # Reconstruct step 30 from current observations. The offline index
        # selects when to intervene, never which alternative to execute.
        n = len(snap["jobs"])
        chunks = sum(-(-s["remaining_bytes"]//self.chunk_bytes) for s in snap["jobs"].values())
        u = sum(s["phase"] in ("queued","compute") for s in snap["jobs"].values())
        unit = (self.tenth_ns*n*(n+chunks+u)+9)//10
        pool = candidates(snap,"rscs",min(5,max(3,100000//unit)))
        values = self.projection(snap,since,pool)
        other = action(pool[values.index(min(values))],since,base)
        check(other!=base_sender,"no change")
        self.original = base_sender
        self.predicted = dict(orders=pool,scores=values,sender=other)
        return other,since,"intervention",orders,costs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    args = p.parse_args()
    root = args.root
    out = root/"interventions"
    v = json.loads((root/"verified/verification.json").read_text())
    meta = checked_json(root/"primary/traces.json",v["traces"])
    protocol = checked_json(root/"primary/protocol.json",meta["protocol"])
    check(sha(root/"verified/choices.csv")==v["choices"] and sha(verify.LIB)==protocol["library"]
          and sha(Path(verify.__file__))==v["verifier"]
          and all(sha(Path(k))==h for k,h in protocol["code"].items()),"inputs changed")
    targets = defaultdict(list)
    with (root/"verified/choices.csv").open() as f:
        for row in csv.DictReader(f):
            if row["reason"] in ("no_gain","continue") and int(row["different"]):
                targets[int(row["gpu"]),int(row["window"])].append((int(row["ordinal"]),row["reason"]))
    native = Projection(verify.LIB)
    rows = []
    coefficient = protocol["tenth_ns"]
    out.mkdir()
    with gzip.GzipFile(out/"outcomes.jsonl.gz","xb",mtime=0) as raw:
        for c,i,jobs in inputs():
            name = f"gpu{c:02}-{i:03}.json.gz"
            path = root/"primary"/name
            check(sha(path)==meta["files"][name],"bad trace")
            with gzip.open(path) as f:
                old = json.load(f)["runs"][PRIMARY]
            for k,reason in targets.get((c,i),[]):
                e = OneChange(jobs,c,PRIMARY,native,coefficient)
                e.target,e.reason,e.capture = k,reason,True
                r = e.run()
                audit = r.pop("audit")
                check(json.loads(json.dumps(r["decisions"][:k]))==old["decisions"][:k]
                      and old["decisions"][k][0]==e.original,"prefix changed")
                for ordinal,(row,b) in enumerate(zip(audit,r["budgets"],strict=True)):
                    row.update(record=b,ordinal=ordinal)
                verify_choice = verify.CheckDecision(native,coefficient)

                def choose(row,sender,ready):
                    if row["ordinal"]==k:
                        check(row["reason"]=="intervention" and sender==e.predicted["sender"]
                              and sender in ready,"invalid intervention")
                        counts = verify_choice(dict(row,reason=reason),e.original,ready)
                        check(verify_choice.details[-1][-1]==1 and verify_choice.previous is None,
                              "invalid change or residual carry state")
                        return counts
                    return verify_choice(row,sender,ready)

                audit_trace(jobs,dict(r,audit=audit),choose)
                differences = [x["jct_us"]-y["jct_us"] for x,y in zip(r["jobs"],old["jobs"],strict=True)]
                record = dict(gpu=c,window=i,ordinal=k,reason=reason,time_us=audit[k]["time_us"],
                              original=e.original,alternative=e.predicted["sender"],
                              delta_jct_us=sum(differences)/len(jobs),
                              delta_wait_us=r["metrics"]["mean_waiting_us"]-old["metrics"]["mean_waiting_us"],
                              jobs_faster=sum(d < -1e-9 for d in differences),
                              jobs_slower=sum(d > 1e-9 for d in differences))
                rows.append(record)
                raw.write((json.dumps(dict(**record,prediction=e.predicted,jobs=r["jobs"]),
                                      allow_nan=False)+"\n").encode())
    check(len(rows)==sum(map(len,targets.values())),"incomplete")
    with (out/"changes.csv").open("x") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary = []
    for c in (8,16,32):
        for reason in ("no_gain","continue"):
            group = [r for r in rows if r["gpu"]==c and r["reason"]==reason]
            x = [r["delta_jct_us"] for r in group]
            summary.append(dict(gpu=c,reason=reason,count=len(x),windows=len({r["window"] for r in group}),
                           better=sum(a < -1e-9 for a in x),tie=sum(abs(a)<=1e-9 for a in x),
                           worse=sum(a > 1e-9 for a in x),min_delta=min(x),max_delta=max(x)))
    write_json(out/"verification.json",dict(script=sha(Path(__file__)),primary=v["traces"],
               changes=sha(out/"changes.csv"),raw=sha(out/"outcomes.jsonl.gz"),summary=summary))
    for x in summary:
        print(x)


if __name__=="__main__":
    main()
