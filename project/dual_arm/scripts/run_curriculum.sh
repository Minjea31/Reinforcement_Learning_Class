#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/../.."
exec ./dual_arm/scripts/run_training.sh --curriculum "$@"
