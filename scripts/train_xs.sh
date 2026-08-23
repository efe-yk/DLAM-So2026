#!/usr/bin/env bash
# Cross-series TFTs: the final configuration plus system-wide and zone-level
# covariate aggregates. Adding those 8 features was worth ~2.9% on a single
# seed (0.1269 -> 0.1232), more than the entire hyperparameter sweep produced
# across three model families.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=.venv/bin/python
for seed in "${@:-1234 2345 3456 4567}"; do
  name="xs_s${seed}"
  [ -f "artifacts/${name}/history.json" ] && { echo "== skip ${name}"; continue; }
  echo "== ${name}"
  $PY -u scripts/train_tft.py --run-name "${name}" --cross-series \
    --target-mode zscore --d-model 64 --encoder-len 336 --decoder-len 336 \
    --lr 1e-3 --dropout 0.1 --batch-size 64 --stride 8 --epochs 5 \
    --val-windows 1 --seed "${seed}" --save-epochs \
    > "artifacts/${name}.log" 2>&1 || { echo "   FAILED"; tail -3 "artifacts/${name}.log"; }
  grep -E "^epoch" "artifacts/${name}.log" | tail -5
done
echo; echo "== cross-series ensemble =="
$PY scripts/blend.py --tft xs_s1234 xs_s2345 xs_s3456 xs_s4567 --val-windows 1
