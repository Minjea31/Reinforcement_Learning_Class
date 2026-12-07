#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
exec ./shelf/scripts/start_shelf_study.sh --mode curriculum --tactile --cartesian-controller --physics-backend cpu "$@"
