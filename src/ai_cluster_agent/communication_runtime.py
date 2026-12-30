"""Deterministic CPU/synthetic collective runtime with a unified event barrier.

This module models protocol order and explicit synthetic durations only. It does
not emulate NCCL, GPU instructions, network wire traffic, or hardware timing.
"""
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class RuntimeEvent:
    seq: int
    time_ps: int
    event_id: str
    kind: str
    rank: int
    phase: str
    depends_on: Tuple[str, ...]
    bytes: int = 0

    def as_dict(self):
        value = {
            "seq": self.seq,
            "time_ps": self.time_ps,
            "id": self.event_id,
            "kind": self.kind,
            "rank": self.rank,
            "phase": self.phase,
            "depends_on": list(self.depends_on),
        }
        if self.bytes:
            value["bytes"] = self.bytes
        return value


class UnifiedEventBarrier:
    """Commit one logical phase only after every participant has submitted it."""

    def __init__(self, participants: Iterable[int]):
        self.participants = tuple(sorted(set(participants)))
        if not self.participants:
            raise ValueError("barrier needs participants")
        self._pending = {}

    def submit(self, phase: str, rank: int, event: RuntimeEvent):
        if rank not in self.participants:
            raise ValueError("unknown barrier participant")
        key = (phase, rank)
        if key in self._pending:
            raise ValueError("duplicate barrier submission")
        self._pending[key] = event

    def ready(self, phase: str) -> bool:
        return all((phase, rank) in self._pending for rank in self.participants)

    def commit(self, phase: str) -> List[RuntimeEvent]:
        if not self.ready(phase):
            raise ValueError("barrier phase is incomplete")
        values = [self._pending.pop((phase, rank)) for rank in self.participants]
        return values


class SyntheticAllReduceRuntime:
    """Run explicit compute/AllReduce rounds with deterministic causal events."""

    def __init__(self, ranks: Iterable[int], *, collective_latency_ps: int = 1,
                 byte_semantics: str = "input_bytes_per_rank"):
        self.ranks = tuple(sorted(set(ranks)))
        if len(self.ranks) < 2:
            raise ValueError("AllReduce requires at least two ranks")
        if collective_latency_ps <= 0:
            raise ValueError("collective latency must be positive")
        if byte_semantics != "input_bytes_per_rank":
            raise ValueError("unsupported byte semantics")
        self.collective_latency_ps = collective_latency_ps
        self.byte_semantics = byte_semantics
        self.time_ps = 0
        self.events: List[RuntimeEvent] = []
        self._last_by_rank: Dict[int, str] = {rank: "" for rank in self.ranks}

    def _emit(self, *, event_id, kind, rank, phase, depends_on, time_ps, bytes=0):
        event = RuntimeEvent(len(self.events), time_ps, event_id, kind, rank, phase,
                             tuple(depends_on), bytes)
        self.events.append(event)
        return event

    def run_round(self, iteration: int, compute_duration_ps: Dict[int, int], bytes_per_rank: int):
        if not isinstance(iteration, int) or iteration < 0:
            raise ValueError("iteration must be nonnegative")
        if set(compute_duration_ps) != set(self.ranks):
            raise ValueError("compute duration must cover every rank")
        if any(not isinstance(v, int) or v <= 0 for v in compute_duration_ps.values()):
            raise ValueError("compute durations must be positive integers")
        if not isinstance(bytes_per_rank, int) or bytes_per_rank <= 0:
            raise ValueError("communication bytes must be a positive integer")
        barrier = UnifiedEventBarrier(self.ranks)
        compute_complete = {}
        for rank in self.ranks:
            previous = [self._last_by_rank[rank]] if self._last_by_rank[rank] else []
            begin_id = f"compute-{iteration}-r{rank}:begin"
            complete_id = f"compute-{iteration}-r{rank}:complete"
            self._emit(event_id=begin_id, kind="compute", rank=rank, phase="begin",
                       depends_on=previous, time_ps=self.time_ps)
            complete_time = self.time_ps + compute_duration_ps[rank]
            complete = self._emit(event_id=complete_id, kind="compute", rank=rank,
                                  phase="complete", depends_on=[begin_id], time_ps=complete_time)
            barrier.submit("compute_complete", rank, complete)
            compute_complete[rank] = complete
        completed = barrier.commit("compute_complete")
        collective_start = max(event.time_ps for event in completed)
        collective_begin = {}
        for rank in self.ranks:
            begin_id = f"allreduce-{iteration}-r{rank}:begin"
            begin = self._emit(event_id=begin_id, kind="collective", rank=rank, phase="begin",
                               depends_on=[compute_complete[rank].event_id], time_ps=collective_start,
                               bytes=bytes_per_rank)
            barrier.submit("collective_begin", rank, begin)
            collective_begin[rank] = begin
        barrier.commit("collective_begin")
        collective_complete_time = collective_start + self.collective_latency_ps
        for rank in self.ranks:
            complete_id = f"allreduce-{iteration}-r{rank}:complete"
            complete = self._emit(event_id=complete_id, kind="collective", rank=rank,
                                  phase="complete", depends_on=[collective_begin[rank].event_id],
                                  time_ps=collective_complete_time, bytes=bytes_per_rank)
            self._last_by_rank[rank] = complete.event_id
        self.time_ps = collective_complete_time
        return {"iteration": iteration, "rank_count": len(self.ranks),
                "bytes_per_rank": bytes_per_rank, "byte_semantics": self.byte_semantics,
                "collective_complete_ps": collective_complete_time}

    def run(self, rounds: Iterable[Tuple[Dict[int, int], int]]):
        summaries = []
        for iteration, (durations, bytes_per_rank) in enumerate(rounds):
            summaries.append(self.run_round(iteration, durations, bytes_per_rank))
        return {"rank_count": len(self.ranks), "rounds": summaries,
                "events": [event.as_dict() for event in self.events],
                "boundary": "explicit CPU/synthetic event protocol; no GPU or network timing"}
