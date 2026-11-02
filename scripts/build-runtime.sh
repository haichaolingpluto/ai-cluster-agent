#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
NS3_ROOT="${NS3_ROOT:-/home/a/ns3/repos/ns-3-allinone/ns-3.37}"
mkdir -p "$PROJECT_ROOT/runs/bin"
g++ -O2 -std=c++17 -I"$PROJECT_ROOT" -I"$NS3_ROOT/build/include" \
  "$PROJECT_ROOT/adapters/ns3/dag-runtime.cc" \
  -L"$NS3_ROOT/build/lib" -Wl,-rpath,"$NS3_ROOT/build/lib" \
  -lns3.37-core-default -lns3.37-network-default -lns3.37-internet-default \
  -lns3.37-point-to-point-default -ljsoncpp \
  -o "$PROJECT_ROOT/runs/bin/dag-runtime"
python3 - "$PROJECT_ROOT" "$NS3_ROOT" <<'PY'
from pathlib import Path
import hashlib,json,sys
root=Path(sys.argv[1]);files=['adapters/ns3/dag-runtime.cc','adapters/ns3/gpu-rpc.h','runtime/resource-manager.h']
manifest={'ns3_root':str(Path(sys.argv[2]).resolve()),'source_sha256':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files},'binary_sha256':hashlib.sha256((root/'runs/bin/dag-runtime').read_bytes()).hexdigest()}
(root/'runs/bin/dag-runtime.build.json').write_text(json.dumps(manifest,indent=2)+'\n')
PY
