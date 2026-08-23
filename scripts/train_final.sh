#!/usr/bin/env bash
# Final models: the sweep's winning configuration, retrained with more data.
#
# The sweep held out 3 blocks (training on 3312 steps) to keep hyperparameter
# selection honest. Selection is done, so the finals give back two of those
# blocks and train on 3984 steps (+20%). One block is still held out, which is
# what lets early stopping pick the epoch by measurement rather than by
# transferring an epoch count across different dataset sizes.
#
# Several seeds are trained because ensembling was the only lever that beat the
# noise floor (+3-5%); errors correlate at ~0.89, so gains are modest but real.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=.venv/bin/python
SEEDS="${*:-1234 2345 3456 4567}"

CONFIG="--target-mode zscore --d-model 64 --encoder-len 336 --decoder-len 336 \
        --lr 1e-3 --dropout 0.1 --batch-size 64 --stride 8 --epochs 5 \
        --val-windows 1 --save-epochs"

for seed in $SEEDS; do
  name="final_s${seed}"
  if [ -f "artifacts/${name}/history.json" ]; then
    echo "== skip ${name}"
    continue
  fi
  echo "== ${name}"
  if ! $PY -u scripts/train_tft.py --run-name "${name}" $CONFIG --seed "${seed}" \
        > "artifacts/${name}.log" 2>&1; then
    echo "   FAILED"; tail -5 "artifacts/${name}.log"; continue
  fi
  grep -E "^epoch" "artifacts/${name}.log" | tail -5
done

echo
echo "== ensemble =="
$PY scripts/ensemble_eval.py --runs $(for s in $SEEDS; do echo -n "final_s${s} "; done) \
  --val-windows 1
