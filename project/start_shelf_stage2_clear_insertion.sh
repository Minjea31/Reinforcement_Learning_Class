#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./scripts/conda_python.sh
export LP_NUM_THREADS=1 MUJOCO_GL=egl
exec taskset -c "${SHELF_CLEAR_CPU:-7}" chrt --idle 0 "$python_bin" -B -m training.shelf_stage2_alignment \
  --variant stage2_grasp_recovery --clear-insertion "$@"
