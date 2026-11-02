#!/usr/bin/env python3
"""Inventory local GPU-training assets without treating source as a trace.

The report is deliberately conservative: source files and single-application
Accel-Sim traces are evidence candidates, not rank-level training captures.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_cluster_agent.trace_catalog import inspect_commandlist, sha256


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def classify_source(path: Path):
    text = path.name.lower()
    parts = "/".join(p.lower() for p in path.parts)
    if "mlperf" in parts and "training" in parts:
        return "mlperf_training_source_only"
    if "deepbench" in parts and ("train" in text or "all_reduce" in text or "allreduce" in text):
        return "deepbench_training_or_collective_source_only"
    if any(token in text for token in ("allreduce", "all_reduce", "nccl")):
        return "collective_source_only"
    return "gpu_training_related_source_candidate"


def source_inventory(root: Path):
    suffixes = {".cu", ".c", ".cc", ".cpp", ".sh", ".xlsx"}
    rows = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or (path.suffix.lower() not in suffixes and
                                  not path.name.lower().startswith("training_mlperf_")):
            continue
        name = path.name.lower()
        parts = "/".join(p.lower() for p in path.parts)
        if not any(token in parts or token in name for token in
                   ("mlperf", "deepbench", "allreduce", "all_reduce", "nccl")):
            continue
        rows.append({"path": str(path.resolve()), "kind": classify_source(path),
                     "size_bytes": path.stat().st_size, "sha256": digest(path)})
    return rows


def trace_inventory(root: Path):
    commandlists = sorted(root.rglob("kernelslist.g"))
    rows = []
    for path in commandlists:
        try:
            inspected = inspect_commandlist(path)
            rows.append({
                "commandlist": str(path.resolve()),
                "commandlist_sha256": inspected["commandlist_sha256"],
                "kernel_count": len(inspected["kernels"]),
                "binary_versions": inspected["binary_versions"],
                "application_family": path.as_posix().lower().split("/hw_run/")[-1].split("/")[0],
                "has_rank_marker": bool(re.search(r"rank|worker|gpu[_-]?[0-9]", path.as_posix(), re.I)),
                "has_collective_marker": bool(re.search(r"allreduce|all_reduce|nccl|collective", path.as_posix(), re.I)),
            })
        except (OSError, ValueError) as error:
            rows.append({"commandlist": str(path.resolve()), "status": "invalid", "error": str(error)})
    return rows


def build_report(search_roots):
    roots = [Path(p).resolve() for p in search_roots]
    roots = [p for p in roots if p.exists()]
    sources = []
    traces = []
    for root in roots:
        sources.extend(source_inventory(root))
        traces.extend(trace_inventory(root))
    source_kinds = {}
    for row in sources:
        source_kinds[row["kind"]] = source_kinds.get(row["kind"], 0) + 1
    valid_traces = [r for r in traces if r.get("status") != "invalid"]
    rank_traces = [r for r in valid_traces if r["has_rank_marker"]]
    collective_traces = [r for r in valid_traces if r["has_collective_marker"]]
    return {
        "schema_version": 1,
        "status": "asset_inventory_only",
        "search_roots": [str(p) for p in roots],
        "source_candidates": sources,
        "source_candidate_counts": source_kinds,
        "trace_bundles": traces,
        "summary": {
            "source_candidate_count": len(sources),
            "commandlist_count": len(traces),
            "valid_commandlist_count": len(valid_traces),
            "rank_marked_commandlist_count": len(rank_traces),
            "collective_marked_commandlist_count": len(collective_traces),
            "rank_level_training_sass_found": False,
            "two_rank_collective_capture_found": False,
            "bindable_ai_template_found": False,
        },
        "boundary": "Inventory records local names, hashes and trace headers; it does not infer training, rank identity, communication bytes, or hardware capture provenance.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True,
                        help="directory to scan; may be repeated")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = build_report(args.root)
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"ERROR: output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
