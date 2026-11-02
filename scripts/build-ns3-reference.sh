#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
NS3_ROOT="${NS3_ROOT:-/home/a/ns3/repos/ns-3-allinone/ns-3.37}"
mkdir -p "$PROJECT_ROOT/runs/bin"
g++ -O2 -std=c++17 -I"$NS3_ROOT/build/include" \
  "$PROJECT_ROOT/adapters/ns3/causal-reference.cc" \
  -L"$NS3_ROOT/build/lib" -Wl,-rpath,"$NS3_ROOT/build/lib" \
  -lns3.37-core-default -lns3.37-network-default -lns3.37-internet-default \
  -lns3.37-point-to-point-default -ljsoncpp \
  -o "$PROJECT_ROOT/runs/bin/causal-reference"
