#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./scripts/conda_python.sh
exec chrt --idle 0 "$python_bin" -B -m training.shelf_stage2_alignment "$@"
