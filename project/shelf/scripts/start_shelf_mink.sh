#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
exec ./shelf/scripts/start_shelf_cartesian.sh --mink-python "${SHELF_MINK_PYTHON:-runtime/shelf_mink/ik-env/bin/python}" "$@"
