#!/usr/bin/env bash
# This rebuilds the existing modified upstream checkout; run after baseline snapshot.
set -euo pipefail
ACCEL_PROJECT_ROOT="${ACCEL_PROJECT_ROOT:-/home/a/accel-sim-framework/gpu-simulator}"
export CUDA_INSTALL_PATH="${CUDA_INSTALL_PATH:-/usr/local/cuda-12.2}"
cd "$ACCEL_PROJECT_ROOT"
set +u
source ./setup_environment.sh release
set -u
make -j"${BUILD_JOBS:-2}"
