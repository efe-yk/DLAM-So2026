#!/usr/bin/env bash
# Package just the source needed to train, for upload to a Colab runtime.
# Data is fetched from Hugging Face inside the notebook, so it is not bundled.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/artifacts/dlam_code.zip}"

mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"

cd "$ROOT"
zip -r "$OUT" src scripts \
  -x '*__pycache__*' '*.pyc' >/dev/null

echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
