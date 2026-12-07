#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
source ./scripts/conda_python.sh

baseline_dir="runs/studies/ppo_a2c_unified_1kg"
default_run_dir="$baseline_dir"
default_catalog="runtime/unified_transport/catalog.json"
baseline_catalog="$baseline_dir/catalog.json"
if [[ ! -f "$baseline_catalog" ]]; then
    baseline_catalog="$default_catalog"
fi
verify_args=()
near_summary_args=()
reward_args=()
catalog_profile=""
if [[ "${1:-}" == --near || "${1:-}" == --milestones ]]; then
    variant="$1"
    shift
    default_run_dir="runs/studies/ppo_a2c_unified_near_pickup"
    default_catalog="runtime/unified_transport/catalog_near.json"
    verify_args=(--near-from "$baseline_catalog")
    near_summary_args=(--baseline-run "$baseline_dir")
    catalog_profile=near_pickup
    if [[ "$variant" == --milestones ]]; then
        default_run_dir="runs/studies/ppo_a2c_unified_milestones"
        default_catalog="runtime/unified_transport/catalog_assisted.json"
        verify_args=(--assisted-from runtime/unified_transport/catalog_near.json)
        reward_args=(--unified-milestones)
        near_summary_args=()
        catalog_profile=assisted_start
    fi
fi
run_dir="${REACHER_UNIFIED_RUN_DIR:-$default_run_dir}"
source_catalog="${REACHER_UNIFIED_CATALOG:-$default_catalog}"
if [[ "${1:-}" == --verify ]]; then
    shift
    exec nice -n 19 "$python_bin" -B -m evaluation.unified_preflight --output "$source_catalog" "${verify_args[@]}" "$@"
fi
if [[ "${1:-}" == --connect ]]; then
    shift
    exec nice -n 19 "$python_bin" -B -m web.study_connection --run-dir "$run_dir" "$@"
fi

mode=pilot
if [[ "${1:-}" == --full ]]; then
    mode=full
    shift
fi
unset requested_steps
unlimited=false
forwarded=()
while (( $# )); do
    case "$1" in
        --total-steps)
            if (( $# < 2 )); then
                echo '--total-steps 뒤에 스텝 수를 지정하세요.' >&2
                exit 2
            fi
            requested_steps="$2"
            shift
            ;;
        --total-steps=*) requested_steps="${1#*=}" ;;
        --unlimited) unlimited=true ;;
        *) forwarded+=("$1") ;;
    esac
    shift
done
if [[ -v requested_steps && ! "$requested_steps" =~ ^[1-9][0-9]*$ ]]; then
    echo '--total-steps는 양의 정수여야 합니다.' >&2
    exit 2
fi
if [[ "$unlimited" == true && ( "$mode" != full || -v requested_steps ) ]]; then
    echo '--unlimited는 --full 실행에서 스텝 수 지정 없이 사용하세요.' >&2
    exit 2
fi
mkdir -p -- "$run_dir"
catalog="$run_dir/catalog.json"
if [[ ! -f "$catalog" ]]; then
    if [[ ! -f "$source_catalog" ]]; then
        echo '먼저 ./dual_arm/scripts/start_unified_study.sh --verify 로 물리·보상 검증을 통과해야 합니다.' >&2
        exit 1
    fi
    "$python_bin" -B - "$source_catalog" "$catalog" <<'PY'
from pathlib import Path
import os
import sys
import tempfile
from training.study_checkpoint import sync_directory

source, target = map(Path, sys.argv[1:])
with tempfile.NamedTemporaryFile(dir=target.parent) as staged:
    staged.write(source.read_bytes())
    staged.flush()
    os.fsync(staged.fileno())
    try:
        os.link(staged.name, target)
    except FileExistsError:
        pass
    sync_directory(target.parent)
PY
fi
if [[ -n "$catalog_profile" ]]; then
    "$python_bin" -B -c 'import json, sys; from pathlib import Path; sys.exit(0 if json.loads(Path(sys.argv[1]).read_text()).get(sys.argv[2]) else "선택한 실험의 검증 카탈로그가 필요합니다.")' "$catalog" "$catalog_profile"
fi

steps="${requested_steps:-262144}"
args=(--parallel 1 --eval-every 131072 --save-every 32768 --record-every 0)
summary_args=(--pilot-steps "$steps" "${near_summary_args[@]}")
if [[ "$mode" == full ]]; then
    if [[ ! -f "$run_dir/pilot_summary.json" ]]; then
        echo '단기 실험 결과가 준비되면 장시간 실행을 시작할 수 있습니다.' >&2
        exit 1
    fi
    steps="${requested_steps:-10000000}"
    args=(--parallel 2 --resume
          --eval-every 262144 --save-every 32768 --record-every 5000000 --record-episodes 5)
    summary_args=(--test)
fi
step_args=(--total-steps "$steps" --stage-max-steps "$steps")
if [[ "$unlimited" == true ]]; then
    step_args=(--unlimited)
fi

run_study() {
    nice -n 19 "$python_bin" -B -m training.compare "${forwarded[@]}" \
      --run-dir "$run_dir" --algorithms ppo a2c --connection-dir runtime/web_connection \
      --stage 3 --level 0 --layout-mode progressive --reward-scheme unified_transport \
      --unified-catalog "$catalog" --no-auto-levels --no-auto-stages \
      --payload-mass 1 --device cpu --rollout-steps 2048 "${reward_args[@]}" "${args[@]}" \
      "${step_args[@]}"
    nice -n 19 "$python_bin" -B -m evaluation.unified_results --run-dir "$run_dir" "${summary_args[@]}"
}
run_study
