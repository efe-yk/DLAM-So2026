#!/usr/bin/env bash
# LSTM runs, on the same protocol and data split as the final TFTs so the two
# architectures are directly comparable.
#
# Dual purpose: the baseline the exposé commits to, and a structurally
# different ensemble member. Seed ensembling of TFTs alone is capped at
# sqrt(0.886) = 5.87% by the members' error correlation, so any further gain
# has to come from an architecture that makes different mistakes.
#
# Three seeds rather than four: the LSTM enters the blend as one voice among
# several, so shaving its seed noise matters less than it does for the
# dominant member. Reported as mean +- std over seeds, never as a lucky single.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=.venv/bin/python
SEEDS="${*:-1234 2345 3456}"

CONFIG="--arch lstm --target-mode zscore --d-model 128 --encoder-len 336 \
        --decoder-len 336 --lr 1e-3 --dropout 0.1 --batch-size 64 --stride 8 \
        --epochs 6 --val-windows 1 --lstm-layers 2 --save-epochs"

for seed in $SEEDS; do
  name="lstm_s${seed}"
  if [ -f "artifacts/${name}/history.json" ]; then
    echo "== skip ${name}"
    continue
  fi
  echo "== ${name}"
  if ! $PY -u scripts/train_tft.py --run-name "${name}" $CONFIG --seed "${seed}" \
        > "artifacts/${name}.log" 2>&1; then
    echo "   FAILED"; tail -5 "artifacts/${name}.log"; continue
  fi
  grep -E "^epoch" "artifacts/${name}.log" | tail -6
done

echo
echo "== LSTM seed ensemble =="
$PY scripts/ensemble_eval.py --runs $(for s in $SEEDS; do echo -n "lstm_s${s} "; done) \
  --val-windows 1

echo
echo "== cross-architecture: TFT seeds + LSTM seeds =="
$PY scripts/ensemble_eval.py \
  --runs final_s1234 final_s2345 final_s3456 final_s4567 \
         $(for s in $SEEDS; do echo -n "lstm_s${s} "; done) \
  --val-windows 1
