#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./scripts/conda_python.sh
if [[ "${1:-}" == --all ]]; then
    shift
    export MUJOCO_GL=egl LP_NUM_THREADS=1
    exec nice -n 19 "$python_bin" -B -m web.training_dashboard "$@"
fi
exec "$python_bin" -B -m web.local_viewer "$@"
