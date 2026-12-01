#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./scripts/conda_python.sh

case "${1:-}" in
  clearance_progress) cpu=8 ;;
  collision_preview) cpu=9 ;;
  reverse_insertion) cpu=12 ;;
  waypoint_insertion) cpu=13 ;;
  *)
    echo "Usage: $0 {clearance_progress|collision_preview|reverse_insertion|waypoint_insertion} [--unlimited --web]" >&2
    exit 2
    ;;
esac
variant="stage2_$1"
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
exec taskset -c "${SHELF_FOLLOWUP_CPU:-$cpu}" chrt --idle 0 "$python_bin" -B -m training.shelf_stage2_alignment \
  --followup "$variant" "$@"
