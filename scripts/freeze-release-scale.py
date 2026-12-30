#!/usr/bin/env python3
"""Build the step 26 cohort and paired development profiles without running policies."""
import argparse
import json
from pathlib import Path

from ai_cluster_agent.release_scale import freeze

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/cluster-trace-gpu-v2020"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(args.data, args.output), indent=2))
