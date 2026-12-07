#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
source ./scripts/conda_python.sh

backend=auto
for ((index=1; index<=$#; index++)); do
    flag="${!index}"
    if [[ "$flag" == --physics-backend && "$index" -lt $# ]]; then
        next=$((index+1))
        backend="${!next}"
    elif [[ "$flag" == --physics-backend=* ]]; then
        backend="${flag#*=}"
    fi
done
gpu_python="${CONDA_PREFIX%/*}/dual-reacher-gpu/bin/python"
if [[ "$backend" != cpu && -x "$gpu_python" ]]; then
    python_bin="$gpu_python"
fi
export LP_NUM_THREADS=1 MUJOCO_GL=egl
exec chrt --idle 0 "$python_bin" -B -m training.shelf_study "$@"
