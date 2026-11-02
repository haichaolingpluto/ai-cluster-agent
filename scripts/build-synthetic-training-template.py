#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ai_cluster_agent.synthetic_training_template import build_synthetic_template
p=argparse.ArgumentParser(description='Explicit synthetic multi-rank GPU-fragment template; never verified training')
p.add_argument('--commandlist',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--message-bytes',type=int,default=1024)
a=p.parse_args()
try:print(json.dumps(build_synthetic_template(a.commandlist,a.source,a.output,a.message_bytes),indent=2))
except (ValueError,OSError,KeyError,TypeError) as e:print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
