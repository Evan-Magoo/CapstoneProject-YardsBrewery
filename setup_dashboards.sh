#!/usr/bin/env bash
# Compatibility entry point: now sets up the single shared environment.
set -euo pipefail
cd -- "$(dirname -- "$(realpath -- "$0")")"
exec bash ./setup.sh "$@"
