"""Frozen, time-ordered scale experiment. No policy outcomes enter selection."""
import hashlib
import importlib.util
import json
from collections import Counter
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path

from .release_inputs import load_complete_jobs
from .release_search import Job

PREVIOUS = Path("runs/release-input-audit-20261117/frozen")
PREVIOUS_AUDIT_SHA = "8130730e8f56e886486f451e32de30ee333f0c91801054e39648b6d1191c1b96"
PROFILE = Path("scripts/benchmark-release-search.py")
SIZES = {"development": 960, "validation": 240, "test": 240}
# Same ID sequence in each cell. Communication stress is a separate synthetic axis.
SCENARIOS = {f"w{width}-x{factor}": (width, factor)
             for width in (24, 48) for factor in (1, 2)}
PARAMETERS = dict(capacity=8, bandwidth=4096, chunk_bytes=16384, latency=.5,
                  max_wait=250, k=6, l=2, epsilon=0, event_budget=200000,
                  rollout_budget=13, rollout_event_budget=200000, skip_forced=True)
POLICIES = ("inherit", "release_set", "search_all")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked_json(path, expected):
    if sha(path) != expected:
        raise ValueError(f"hash mismatch: {path}")
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    return sha(path)


def previous_inputs():
    audit = checked_json(PREVIOUS / "audit.json", PREVIOUS_AUDIT_SHA)
    ids = {row[1] for selection in audit["legacy_selection"].values() for row in selection}
    for name, entry in audit["splits"].items():
        rows = checked_json(PREVIOUS / f"{name}.json", entry["sha256"])
        ids.update(row["job_id"] for row in rows)
    return audit, ids


def chronological_splits(rows, cutoff, excluded, sizes):
    """Require sorted, unique complete jobs. Keep splits strictly separated even on ties."""
    last = Decimal(cutoff)
    seen = set(excluded)
    pool = [r for r in rows if Decimal(r["arrival_raw"]) > last]
    if pool != sorted(pool, key=lambda r: (Decimal(r["arrival_raw"]), r["job_id"])):
        raise ValueError("unsorted input")
    cursor, splits, skipped = 0, {}, []
    for name, size in sizes.items():
        if cursor:
            while cursor < len(pool) and Decimal(pool[cursor]["arrival_raw"]) == last:
                skipped.append(pool[cursor]["job_id"])
                cursor += 1
        block = pool[cursor:cursor+size]
        if size < 1 or len(block) != size:
            raise ValueError("insufficient fresh jobs")
        for r in block:
            if r["job_id"] in seen:
                raise ValueError("duplicate or historical job")
            seen.add(r["job_id"])
        splits[name] = block
        last = Decimal(block[-1]["arrival_raw"])
        cursor += size
    return splits, skipped


def profiles(rows, width, factor, synthetic_job):
    if len(rows) % width or not rows or (width, factor) not in SCENARIOS.values():
        raise ValueError("invalid scenario or partial window")
    windows = []
    for start in range(0, len(rows), width):
        block = rows[start:start+width]
        anchor = float(block[0]["arrival_raw"])
        jobs = []
        for r in block:
            job = synthetic_job((float(r["arrival_raw"]), r["job_id"], r["total_gpus"]), anchor, 8)
            jobs.append(replace(job, input_bytes_per_rank=factor * job.input_bytes_per_rank))
        windows.append(jobs)
    return windows


def freeze(data, out):
    if out.exists():
        raise FileExistsError(out)
    previous, excluded = previous_inputs()
    for name, info in previous["source_hashes"].items():
        if sha(data / f"pai_{name}_table.csv") != info["sha256"]:
            raise ValueError(f"source changed: {name}")
    for p in (PROFILE, Path("src/ai_cluster_agent/release_inputs.py"),
              Path("src/ai_cluster_agent/release_search.py")):
        if sha(p) != previous["generator_hashes"][str(p)]:
            raise ValueError(f"frozen dependency changed: {p}")
    strict, counts = load_complete_jobs(data, min_gpus=2, capacity=8)
    cutoff = previous["splits"]["test"]["last_arrival"]
    splits, skipped = chronological_splits(strict, cutoff, excluded, SIZES)
    spec = importlib.util.spec_from_file_location("synthetic_profile", PROFILE)
    profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile)
    report = dict(schema_version=2, previous_audit_sha256=PREVIOUS_AUDIT_SHA,
                  source_sha256={k: v["sha256"] for k,v in previous["source_hashes"].items()},
                  strict_audit=counts, cutoff_exclusive=cutoff, boundary_tie_skipped_ids=skipped,
                  splits={}, scenarios={}, parameters=PARAMETERS, policies=POLICIES,
                  selection="First complete jobs after prior test by exact start_time and ID. "
                            "No result-based filtering. Holdouts are input-only.",
                  model="GPU requests and start_time proxy from source. Within-window gaps / 10000. "
                        "Virtual GPU placement, compute, post, bytes and predictions are synthetic. "
                        "x2 doubles only per-rank input bytes. One serialized bottleneck.",
                  code_sha256={str(p): sha(p) for p in (PROFILE, Path("src/ai_cluster_agent/release_inputs.py"),
                      Path("src/ai_cluster_agent/release_search.py"), Path("src/ai_cluster_agent/release_fair.py"),
                      Path("src/ai_cluster_agent/release_scale.py"))})
    out.mkdir(parents=True)
    for name, rows in splits.items():
        report["splits"][name] = dict(count=len(rows), first_arrival=rows[0]["arrival_raw"],
            last_arrival=rows[-1]["arrival_raw"], gpu_counts=dict(Counter(r["total_gpus"] for r in rows)),
            sha256=write_json(out / f"{name}.json", rows))
    for name, (width, factor) in SCENARIOS.items():
        blocks = profiles(splits["development"], width, factor, profile.synthetic_job)
        payload = dict(split="development", scenario=name,
                       windows=[[asdict(j) for j in block] for block in blocks])
        report["scenarios"][name] = dict(window_size=width, payload_factor=factor,
            windows=len(blocks), sha256=write_json(out / f"development-{name}.json", payload))
    write_json(out / "audit.json", report)
    return report


def load_development(root):
    """Benchmark accepts only the predeclared development scenarios."""
    audit = json.loads((root / "audit.json").read_text())
    if (audit["previous_audit_sha256"] != PREVIOUS_AUDIT_SHA or audit["parameters"] != PARAMETERS
            or tuple(audit["policies"]) != POLICIES or set(audit["scenarios"]) != set(SCENARIOS)):
        raise ValueError("unexpected experiment protocol")
    for name, digest in audit["code_sha256"].items():
        if sha(Path(name)) != digest:
            raise ValueError(f"frozen code changed: {name}")
    rows = checked_json(root / "development.json", audit["splits"]["development"]["sha256"])
    ids = [r["job_id"] for r in rows]
    if len(ids) != SIZES["development"] or len(set(ids)) != len(ids):
        raise ValueError("invalid development IDs")
    old = checked_json(PREVIOUS / "audit.json", PREVIOUS_AUDIT_SHA)
    if any(Decimal(r["arrival_raw"]) <= Decimal(old["splits"]["test"]["last_arrival"]) for r in rows):
        raise ValueError("prior data in development")
    for name, (width, factor) in SCENARIOS.items():
        data = checked_json(root / f"development-{name}.json", audit["scenarios"][name]["sha256"])
        windows = data["windows"]
        if (data["split"] != "development" or data["scenario"] != name
                or any(len(block) != width for block in windows)
                or [j["id"] for block in windows for j in block] != ids):
            raise ValueError("development scenario identity mismatch")
        for index, block in enumerate(windows):
            yield name, index, [Job(**{**j, "placement": tuple(j["placement"])}) for j in block]
