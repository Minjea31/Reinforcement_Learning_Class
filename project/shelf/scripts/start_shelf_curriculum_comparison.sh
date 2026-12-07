#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
source ./scripts/conda_python.sh
export LP_NUM_THREADS=1 MUJOCO_GL=egl

if (( $# )); then
  exec chrt --idle 0 "$python_bin" -B -m training.shelf_curriculum_comparison "$@"
fi

catalog=runtime/shelf_mixed_starts/catalog.json
if [[ ! -s "$catalog" ]]; then
  chrt --idle 0 "$python_bin" -B -m evaluation.shelf_mixed_starts \
    runtime/shelf_final_boss_stage2_tall/catalog.json "$catalog"
fi

for stage in 1 2; do
  for member in standard:31 standard:41 standard:51 narrow:31 deep:31; do
    IFS=: read -r architecture seed <<< "$member"
    unit="shelf-mixed-stage${stage}-${architecture}-${seed}.service"
    if systemctl --user is-active --quiet "$unit"; then
      continue
    fi
    if [[ "$(systemctl --user show -p LoadState --value "$unit")" == loaded ]]; then
      systemctl --user start "$unit"
    else
      systemd-run --user --unit="$unit" --property=Type=exec --property=Nice=19 \
        --property=IOSchedulingClass=idle --working-directory="$PWD" \
        --setenv="CONDA_PREFIX=$CONDA_PREFIX" --setenv="CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-dual-reacher}" \
        "$PWD/shelf/scripts/start_shelf_curriculum_comparison.sh" "$stage" "$architecture" "$seed"
    fi
  done
done
