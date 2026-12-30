#!/usr/bin/env python3
"""Summarize action-order divergence from the step-32 frozen run files."""
import argparse
import csv
import gzip
import hashlib
import json
import statistics
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sends(run):
    return [event["job"] for event in run["events"] if event["event"] == "send"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    rows = []
    source_hashes = {}
    for path in sorted((args.root / "results").glob("*.json.gz")):
        source_hashes[path.name] = sha(path)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            item = json.load(stream)
        guided = sends(item["runs"]["release_set"])
        plain = sends(item["runs"]["search_all"])
        if len(guided) != len(plain):
            raise ValueError("paired action sequences have different lengths")
        different = sum(a != b for a, b in zip(guided, plain))
        rows.append(dict(overlap=item["overlap"], service=item["service"],
                         seed=item["seed"], sends=len(guided),
                         different_sends=different,
                         different_rate=different / len(guided) if guided else 0.0))
    if len(rows) != 80:
        raise ValueError("expected all 80 frozen windows")
    csv_path = args.output / "actions.csv"
    with csv_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cells = []
    for overlap in ("one_owner", "two_owner"):
        for service in ("symmetric", "asymmetric"):
            block = [row for row in rows
                     if row["overlap"] == overlap and row["service"] == service]
            cells.append(dict(overlap=overlap, service=service, windows=len(block),
                mean_send_divergence=statistics.mean(row["different_rate"] for row in block),
                windows_with_divergence=sum(row["different_sends"] > 0 for row in block)))
    report = dict(windows=len(rows), policy_pair="release_set vs search_all",
                  definition="fraction of serialized send events whose job differs at the same event index",
                  source_hashes=source_hashes, actions_sha256=sha(csv_path), cells=cells)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(cells, indent=2))


if __name__ == "__main__":
    main()
