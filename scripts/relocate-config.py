#!/usr/bin/env python3
"""Rewrite absolute local paths in a config copy for a new WSL checkout."""
import argparse
import json
from pathlib import Path


def replace_paths(value, replacements):
    if isinstance(value, dict):
        return {k: replace_paths(v, replacements) for k, v in value.items()}
    if isinstance(value, list):
        return [replace_paths(v, replacements) for v in value]
    if isinstance(value, str):
        for old, new in replacements:
            if value == old or value.startswith(old + "/"):
                return new + value[len(old):]
    return value


def relocate(source, output, project_root, ns3_root, accel_root, cuda_root):
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    config = json.loads(source.read_text())
    old_project = "/home/a/projects/ai-cluster-agent"
    old_ns3 = "/home/a/ns3/repos/ns-3-allinone/ns-3.37"
    old_accel = "/home/a/accel-sim-framework/gpu-simulator"
    old_cuda = "/usr/local/cuda-12.2"
    replacements = [
        (old_project, str(Path(project_root).resolve())),
        (old_ns3, str(Path(ns3_root).resolve())),
        (old_accel, str(Path(accel_root).resolve())),
        (old_cuda, str(Path(cuda_root).resolve())),
    ]
    relocated = replace_paths(config, replacements)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(relocated, ensure_ascii=False, indent=2) + "\n")
    return relocated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--ns3-root", required=True)
    parser.add_argument("--accel-root", required=True)
    parser.add_argument("--cuda-root", required=True)
    args = parser.parse_args()
    try:
        value = relocate(args.source, args.output, args.project_root,
                         args.ns3_root, args.accel_root, args.cuda_root)
        print(json.dumps({"output": str(Path(args.output).resolve()),
                          "schema_version": value.get("schema_version"),
                          "paths": value.get("paths", {})}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")


if __name__ == "__main__":
    main()
