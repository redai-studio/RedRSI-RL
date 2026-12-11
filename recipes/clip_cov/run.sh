#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$ROOT/redrsi-rl" up "$ROOT/recipes/clip_cov/redrsi.yaml" "$@"
