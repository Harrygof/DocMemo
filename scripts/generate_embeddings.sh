#!/usr/bin/env bash
set -euo pipefail

DOCMEMO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$DOCMEMO_ROOT"

exec python "$DOCMEMO_ROOT/preprocess/generate_embeddings.py" "$@"
