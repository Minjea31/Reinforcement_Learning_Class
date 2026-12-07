#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
mode=${1:-}
case "$mode" in
    warehouse_route_preview_gate10_reaim_damaged_wide_transition_escape_scratch_curriculum|warehouse_route_preview_gate10_reaim_damaged_wide_transition_escape_scratch_unified) shift ;;
    warehouse_route_preview_gate10_reaim_damaged_wide_transition_escape_curriculum|warehouse_route_preview_gate10_reaim_damaged_wide_transition_escape_unified) shift ;;
    warehouse_route_preview_gate10_reaim_damaged_wide_transition_curriculum|warehouse_route_preview_gate10_reaim_damaged_wide_transition_unified) shift ;;
    curriculum|unified|followup|warehouse_curriculum|warehouse_unified|warehouse_route_curriculum|warehouse_route_unified|warehouse_route_preview_curriculum|warehouse_route_preview_unified|warehouse_route_preview_conservation_curriculum|warehouse_route_preview_miss35_curriculum|warehouse_route_preview_miss35_unified|warehouse_route_preview_gate10_curriculum|warehouse_route_preview_gate10_unified|warehouse_route_preview_gate10_wall_curriculum|warehouse_route_preview_gate10_wall_unified|warehouse_route_preview_gate10_reaim_curriculum|warehouse_route_preview_gate10_reaim_unified|warehouse_route_preview_gate10_reaim_damaged_unified|warehouse_route_preview_gate10_reaim_damaged_wide_unified|warehouse_route_preview_gate10_reaim_damaged_wide_recovery_unified) shift ;;
    *) printf '%s\n' "Usage: $0 MODE [OPTIONS]" "Run python -m training.fire_suppression --help for the available modes." >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
case "$mode" in
    warehouse_*) run="runs/experiments/fire_${mode}/ppo" ;;
    *) run="runs/experiments/fire_grid_${mode}/ppo" ;;
esac
resume=()
if [[ -d "$run/latest" || -d "$run/latest.previous" ]]; then
    resume=(--resume)
fi
exec "${CONDA_PREFIX:?Activate the dual-reacher conda environment first}/bin/python" -B \
    -m training.fire_suppression --mode "$mode" "${resume[@]}" "$@"
