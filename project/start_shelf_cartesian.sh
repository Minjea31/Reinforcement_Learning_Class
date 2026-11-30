#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec ./start_shelf_study.sh --mode curriculum --tactile --cartesian-controller --physics-backend cpu "$@"
