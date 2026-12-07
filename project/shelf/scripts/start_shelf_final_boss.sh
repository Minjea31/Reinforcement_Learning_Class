#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
source ./scripts/conda_python.sh
export LP_NUM_THREADS=1 MUJOCO_GL=egl
exec chrt --idle 0 "$python_bin" -B -m training.shelf_final_boss "$@"
