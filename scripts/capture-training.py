#!/usr/bin/env python3
"""Capture actual CPU training, inspect GPU readiness, or verify saved evidence."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.training_capture import capture_cpu, environment, verify_capture
from ai_cluster_agent.job_workload import dump


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='command', required=True)
    probe = subs.add_parser('probe'); probe.add_argument('--output', required=True)
    capture = subs.add_parser('cpu'); capture.add_argument('--output', required=True); capture.add_argument('--iterations', type=int, default=2)
    verify = subs.add_parser('verify'); verify.add_argument('--capture', required=True); verify.add_argument('--output', required=True)
    args = p.parse_args()
    try:
        path = Path(args.output)
        if path.exists():
            raise ValueError('output exists')
        if args.command == 'cpu':
            result = capture_cpu(path, args.iterations)
        else:
            result = environment() if args.command == 'probe' else verify_capture(args.capture)
            path.parent.mkdir(parents=True, exist_ok=True); dump(path, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError, ImportError) as error:
        print(f'ERROR: {error}', file=sys.stderr); return 1


if __name__ == '__main__':
    sys.exit(main())
