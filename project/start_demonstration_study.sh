#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./scripts/conda_python.sh
exec nice -n 19 "$python_bin" -B -m training.demonstration_study "$@"
