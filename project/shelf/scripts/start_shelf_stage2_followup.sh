#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
source ./scripts/conda_python.sh

case "${1:-}" in
  clearance_progress|collision_preview|reverse_insertion|waypoint_insertion|straight_insertion) ;;
  aligned_insertion) ;;
  *)
    echo "Usage: $0 {clearance_progress|collision_preview|reverse_insertion|waypoint_insertion|straight_insertion|aligned_insertion} [--unlimited --web]" >&2
    exit 2
    ;;
esac
variant="stage2_$1"
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
exec chrt --idle 0 "$python_bin" -B -m training.shelf_stage2_alignment \
  --followup "$variant" "$@"
