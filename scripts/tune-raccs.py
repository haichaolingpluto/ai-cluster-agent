#!/usr/bin/env python3
import argparse, hashlib, importlib.util, json
from pathlib import Path
from ai_cluster_agent.concurrent_scheduler import ConcurrentCommunicationScheduler

spec=importlib.util.spec_from_file_location("experiment", Path(__file__).with_name("run-scheduling-experiment.py"))
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def metric(result):
    jobs=result["jobs"]
    return result["makespan_ps"] + sum(j["waiting_ps"] for j in jobs) / max(1, len(jobs))

def split(jobs):
    parts={"train":[],"validation":[],"test":[]}
    for job in jobs:
        bucket=int(hashlib.sha256(job.job_id.encode()).hexdigest()[:2],16)%10
        parts["train" if bucket < 6 else "validation" if bucket < 8 else "test"].append(job)
    return parts

def run(jobs, policy, weights=None):
    return ConcurrentCommunicationScheduler(8, policy=policy, bandwidth_bytes_per_ps=32, latency_ps=10, alpha=0.5, raccs_weights=weights).run(jobs)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/cluster-trace-gpu-v2020"); ap.add_argument("--output",required=True); ap.add_argument("--limit",type=int,default=300); args=ap.parse_args()
    jobs=[job for job in mod.load_jobs(Path(args.data),args.limit) if job.gpu_request <= 8]; parts=split(jobs)
    candidates=[]
    for duration in [0.0,0.25,0.5,1.0,2.0]:
      for communication in [0.0,0.25,0.5,1.0,2.0]:
       for age in [0.0,0.05,0.1,0.25,0.5]:
        for gpu in [0.0,0.1,0.25]: candidates.append({"duration":duration,"communication":communication,"age":age,"gpu":gpu})
    best=min(candidates,key=lambda w: metric(run(parts["validation"],"raccs",w)))
    policies={}
    for policy in ["fcfs","sjf","contention_aware"]:
        policies[policy]=mod.summarize(run(parts["test"],policy))
    policies["raccs"]=mod.summarize(run(parts["test"],"raccs",best))
    out={"schema_version":1,"job_count":len(jobs),"split_counts":{k:len(v) for k,v in parts.items()},"selected_weights":best,"validation_objective":"makespan + mean waiting time","policies_test":policies,"boundary":"CPU/synthetic comparison; durations and communication are deterministic synthetic parameters"}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); Path(args.output).write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n"); print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
