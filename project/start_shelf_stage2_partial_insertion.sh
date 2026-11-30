#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec ./start_shelf_stage2_alignment.sh "$@" --variant stage2_partial_insertion
