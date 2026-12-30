"""Fixed placement, non-preemptive chunked shared-link reference model.

Time unit: synthetic microseconds (us). Link serves one aggregate ring-payload
chunk at a time; no packet TCP/NCCL simulation. GPU IDs are virtual leases.
Policy observes arrived jobs, byte progress and declared predictions only.
"""
from dataclasses import dataclass, asdict
from itertools import permutations
import copy
import math


@dataclass(frozen=True)
class Job:
    id: str
    arrival_us: float
    placement: tuple
    compute_us: float
    post_us: float
    input_bytes_per_rank: int
    predicted_compute_us: float
    predicted_post_us: float

    @property
    def payload_bytes(self):
        # Aggregate directed ring payload: n * 2(n-1)/n * input.
        return 2 * (len(self.placement) - 1) * self.input_bytes_per_rank


def validate(jobs, capacity, bandwidth, chunk_bytes, latency, max_wait):
    if type(capacity) is not int or capacity < 1:
        raise ValueError("positive integer capacity required")
    if not jobs or len({j.id for j in jobs}) != len(jobs):
        raise ValueError("nonempty unique jobs required")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("positive finite bandwidth required")
    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("positive integer chunk bytes required")
    if not math.isfinite(latency) or latency < 0 or not math.isfinite(max_wait) or max_wait <= 0:
        raise ValueError("invalid latency/wait threshold")
    for j in jobs:
        if not j.id or not isinstance(j.id, str):
            raise ValueError("invalid job ID")
        if not j.placement or len(set(j.placement)) != len(j.placement):
            raise ValueError("unique placement required")
        if any(type(g) is not int or not 0 <= g < capacity for g in j.placement):
            raise ValueError("placement exceeds capacity")
        if any(not math.isfinite(x) or x < 0 for x in
               (j.arrival_us, j.compute_us, j.post_us, j.predicted_compute_us, j.predicted_post_us)):
            raise ValueError("nonnegative finite times required")
        if type(j.input_bytes_per_rank) is not int or j.input_bytes_per_rank < 0:
            raise ValueError("nonnegative integer bytes required")


class Engine:
    def __init__(self, jobs, capacity=8, bandwidth=1024, chunk_bytes=65536,
                 latency=1, max_wait=100000, policy="shortest", k=4, l=2,
                 epsilon=0, event_budget=100000, record=True):
        validate(jobs, capacity, bandwidth, chunk_bytes, latency, max_wait)
        if policy not in {"fifo", "shortest", "gpu_release", "inherit", "release_set", "search_all"}:
            raise ValueError("unknown policy")
        if type(k) is not int or k < 1 or type(l) is not int or not 1 <= l <= 3:
            raise ValueError("invalid search limits")
        if not math.isfinite(epsilon) or epsilon < 0 or event_budget < 1:
            raise ValueError("invalid budget/epsilon")
        self.jobs = {j.id: j for j in jobs}
        self.pending = sorted(self.jobs, key=lambda i: (self.jobs[i].arrival_us, i))
        self.capacity, self.bandwidth, self.chunk_bytes = capacity, bandwidth, chunk_bytes
        self.latency, self.max_wait = latency, max_wait
        self.policy, self.k, self.l, self.epsilon = policy, k, l, epsilon
        self.event_budget, self.record = event_budget, record
        self.now = 0.
        self.states, self.owners = {}, {}
        self.link = None
        self.events, self.decisions = [], []
        self.candidate_evaluations = 0

    def log(self, event, **values):
        if self.record:
            self.events.append(dict(time_us=self.now, event=event, **values))

    def finish(self, i):
        s = self.states[i]
        s.update(phase="done", finish=self.now)
        for g in self.jobs[i].placement:
            assert self.owners.pop(g) == i
        self.log("release", job=i)

    def settle(self):
        # Receive completion precedes post-compute and release.
        if self.link and self.link[0] <= self.now:
            _, i, amount = self.link
            self.link = None
            s = self.states[i]
            s["remaining"] -= amount
            self.log("receive", job=i, bytes=amount)
            if s["remaining"]:
                s.update(phase="ready", ready=self.now)
            else:
                s.update(phase="post", phase_start=self.now,
                         end=self.now + self.jobs[i].post_us)
        # Close zero-duration dependencies before any policy snapshot.
        for _ in range(3):
            changed = False
            for i, s in self.states.items():
                if s["phase"] in {"compute", "post"} and s["end"] <= self.now:
                    changed = True
                    if s["phase"] == "post":
                        self.finish(i)
                    else:
                        self.log("compute_done", job=i)
                        if s["remaining"]:
                            s.update(phase="ready", ready=self.now)
                        else:
                            s.update(phase="post", phase_start=self.now,
                                     end=self.now + self.jobs[i].post_us)
            if not changed:
                break
        while self.pending and self.jobs[self.pending[0]].arrival_us <= self.now:
            i = self.pending.pop(0)
            self.states[i] = dict(phase="queued", remaining=self.jobs[i].payload_bytes)
            self.log("arrive", job=i)
        # Fixed FCFS-feasible admission and fixed GPU IDs, identical for all policies.
        for i in self.waiting():
            j = self.jobs[i]
            if all(g not in self.owners for g in j.placement):
                for g in j.placement:
                    self.owners[g] = i
                self.states[i].update(phase="compute", start=self.now,
                                      phase_start=self.now, end=self.now+j.compute_us)
                self.log("admit", job=i, placement=list(j.placement))
        # Newly admitted zero compute/post closures.
        for i, s in self.states.items():
            if s["phase"] == "compute" and s["end"] <= self.now:
                self.log("compute_done", job=i)
                if s["remaining"]:
                    s.update(phase="ready", ready=self.now)
                else:
                    s.update(phase="post", phase_start=self.now,
                             end=self.now + self.jobs[i].post_us)
            if s["phase"] == "post" and s["end"] <= self.now:
                self.finish(i)
        # Caller repeats settle if immediate releases enable another admission.

    def waiting(self):
        return sorted((i for i, s in self.states.items() if s["phase"] == "queued"),
                      key=lambda i: (self.jobs[i].arrival_us, i))

    def ready(self):
        return [i for i, s in self.states.items() if s["phase"] == "ready"]

    def base(self, ready):
        return min(ready, key=lambda i: (self.states[i]["remaining"], i))

    def preferred(self, order=()):
        ready = self.ready()
        overdue = [i for i in ready if self.now - self.states[i]["ready"] >= self.max_wait]
        if overdue:
            return min(overdue, key=lambda i: (self.states[i]["ready"], i))
        return next((i for i in order if i in ready), self.base(ready))

    def snapshot(self):
        # No pending arrivals or actual duration/end deadline in policy input.
        return dict(time_us=self.now, owners=dict(self.owners), jobs={
            i: dict(arrival_us=self.jobs[i].arrival_us, placement=list(self.jobs[i].placement),
                    phase=s["phase"], remaining_bytes=s["remaining"],
                    predicted_compute_us=self.jobs[i].predicted_compute_us,
                    predicted_post_us=self.jobs[i].predicted_post_us,
                    elapsed_us=self.now-s.get("phase_start", self.now))
            for i, s in self.states.items() if s["phase"] != "done"})

    def candidates(self):
        orders = [()]
        if self.policy == "search_all":
            # Same candidate-count budget, not a clairvoyant optimum.
            for n in range(1, self.l+1):
                for order in permutations(sorted(self.ready()), n):
                    if len(orders) >= 1+self.k*math.factorial(self.l):
                        return orders
                    orders.append(order)
        else:
            for q in self.waiting()[:self.k]:
                owners = sorted({self.owners[g] for g in self.jobs[q].placement if g in self.owners})
                if 1 <= len(owners) <= self.l:
                    for order in permutations(owners):
                        if order not in orders:
                            orders.append(order)
        return orders

    def rollout(self, order):
        # Construct from observed state and explicit estimates only.
        observed = [i for i, s in self.states.items() if s["phase"] != "done"]
        if not observed:
            return 0.
        projected_jobs = [Job(i, self.jobs[i].arrival_us, self.jobs[i].placement,
                              self.jobs[i].predicted_compute_us, self.jobs[i].predicted_post_us,
                              self.jobs[i].input_bytes_per_rank, self.jobs[i].predicted_compute_us,
                              self.jobs[i].predicted_post_us) for i in observed]
        e = Engine(projected_jobs, self.capacity, self.bandwidth, self.chunk_bytes,
                   self.latency, self.max_wait, event_budget=self.event_budget, record=False)
        e.pending = []
        e.now = self.now
        e.owners = self.owners.copy()
        e.states = {i: copy.deepcopy(self.states[i]) for i in observed}
        # Called at link-idle boundary only; never cancel in-flight bytes.
        assert self.link is None
        for i, s in e.states.items():
            if s["phase"] in {"compute", "post"}:
                predicted = (e.jobs[i].compute_us if s["phase"] == "compute" else e.jobs[i].post_us)
                s["end"] = self.now + max(0., predicted - (self.now-s["phase_start"]))
        e.execute(order=order)
        return sum(s["finish"]-self.now for s in e.states.values())

    def choose(self):
        ready = self.ready()
        base = self.preferred()
        if self.policy == "fifo":
            return min(ready, key=lambda i: (self.states[i]["ready"], i))
        if self.now-self.states[base]["ready"] >= self.max_wait or self.policy == "shortest":
            return base
        if self.policy == "gpu_release":
            return min(ready, key=lambda i: (self.states[i]["remaining"]/len(self.jobs[i].placement), i))
        if self.policy == "inherit":
            for q in self.waiting():
                owners = {self.owners[g] for g in self.jobs[q].placement if g in self.owners}
                match = [i for i in ready if i in owners]
                if match:
                    return self.base(match)
            return base
        scores = []
        fallback = None
        for order in self.candidates():
            try:
                score = self.rollout(order)
                self.candidate_evaluations += 1
                scores.append((order, score))
            except RuntimeError:
                fallback = "rollout_event_budget_or_no_progress"
                break
        selected = ()
        if not fallback and scores:
            best = min(scores, key=lambda x: x[1])  # base first wins equal scores
            if scores[0][1]-best[1] > self.epsilon:
                selected = best[0]
        action = self.preferred(selected)
        if self.record:
            self.decisions.append(dict(snapshot=self.snapshot(),
                                       scores=[dict(owners=list(o), predicted_cost=c) for o,c in scores],
                                       chosen=action, fallback=fallback))
        return action

    def execute(self, order=None):
        for _ in range(self.event_budget):
            # Bounded same-time closure, including new zero-duration admissions.
            for _ in range(len(self.jobs)+1):
                before = tuple((i, s["phase"]) for i, s in self.states.items())
                self.settle()
                if before == tuple((i, s["phase"]) for i, s in self.states.items()):
                    break
            if not self.pending and all(s["phase"] == "done" for s in self.states.values()):
                return
            if self.link is None and self.ready():
                i = self.preferred(order) if order is not None else self.choose()
                amount = min(self.chunk_bytes, self.states[i]["remaining"])
                self.states[i]["phase"] = "sending"
                self.link = (self.now + self.latency + amount/self.bandwidth, i, amount)
                self.log("send", job=i, bytes=amount, phase="aggregate_ring_payload")
            times = [self.jobs[self.pending[0]].arrival_us] if self.pending else []
            times += [s["end"] for s in self.states.values() if s["phase"] in {"compute", "post"}]
            if self.link:
                times.append(self.link[0])
            future = [t for t in times if t > self.now]
            if not future:
                raise RuntimeError("no progress; unresolved jobs retained")
            self.now = min(future)
        raise RuntimeError("event budget exhausted; unresolved jobs retained")

    def run(self):
        self.execute()
        rows = [dict(id=i, arrival_us=j.arrival_us, start_us=self.states[i]["start"],
                     finish_us=self.states[i]["finish"], gpus=len(j.placement),
                     waiting_us=self.states[i]["start"]-j.arrival_us,
                     jct_us=self.states[i]["finish"]-j.arrival_us) for i,j in self.jobs.items()]
        return dict(policy=self.policy, jobs=rows, events=self.events, decisions=self.decisions,
                    metrics=dict(completed=len(rows), mean_jct_us=sum(r["jct_us"] for r in rows)/len(rows),
                                 mean_waiting_us=sum(r["waiting_us"] for r in rows)/len(rows),
                                 max_waiting_us=max(r["waiting_us"] for r in rows),
                                 makespan_us=max(r["finish_us"] for r in rows)-min(r["arrival_us"] for r in rows),
                                 candidate_evaluations=self.candidate_evaluations),
                    boundary="synthetic aggregate ring payload on serialized shared bottleneck; fixed placement/admission; no TCP/NCCL or GPU timing")
