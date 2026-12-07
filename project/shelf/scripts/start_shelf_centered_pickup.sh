#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
exec ./shelf/scripts/start_shelf_study.sh --mode curriculum --tactile --centered-pickup --physics-backend cpu \
    --run-root runs/studies/shelf_centered_pickup \
    --catalog runtime/shelf_sorting_centered_pickup/catalog.json "$@"
