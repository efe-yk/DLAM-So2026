#!/usr/bin/env bash
# Sequential hyperparameter sweep. Each run writes to artifacts/<name>/.
# Compare with:  .venv/bin/python scripts/compare_runs.py
#
# Calibrated to two measured facts:
#   1. Holdout WAPE saturates at epoch 2-3 and degrades after, so runs are
#      short (5 epochs). Long schedules waste time and overfit.
#   2. Block-to-block std is ~0.009, so the 3-block mean carries ~+-0.005
#      noise. Only differences above ~0.01 are real; everything else needs
#      repeated seeds to resolve.
#
# Usage:  bash scripts/sweep.sh [phase]
#   phase: mode | lr | capacity | seeds | all   (default: all)

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY=.venv/bin/python
PHASE="${1:-all}"
COMMON="--encoder-len 336 --decoder-len 336 --batch-size 64 --stride 8 \
        --val-windows 3 --epochs 5 --save-epochs"

run() {
  local name="$1"; shift
  if [ -f "artifacts/${name}/history.json" ]; then
    echo "== skip ${name} (already done)"
    return 0
  fi
  echo "== ${name}  $*"
  if ! $PY -u scripts/train_tft.py --run-name "${name}" $COMMON "$@" \
        > "artifacts/${name}.log" 2>&1; then
    echo "   FAILED (see artifacts/${name}.log)"
    tail -5 "artifacts/${name}.log"
    return 0
  fi
  grep -E "^epoch" "artifacts/${name}.log" | sort -t' ' -k5 -g | head -1
}

mkdir -p artifacts

# Phase 1: does modelling the climatology residual beat plain z-scoring?
# This is the one change expected to exceed the noise floor.
if [ "$PHASE" = "mode" ] || [ "$PHASE" = "all" ]; then
  run sw_zscore --target-mode zscore        --lr 1e-3 --dropout 0.1 --d-model 64
  run sw_clim   --target-mode clim_residual --lr 1e-3 --dropout 0.1 --d-model 64
fi

# Phase 2: learning rate, on the climatology-residual parametrisation.
if [ "$PHASE" = "lr" ] || [ "$PHASE" = "all" ]; then
  run sw_lr3e4 --target-mode clim_residual --lr 3e-4 --dropout 0.1 --d-model 64
  run sw_lr2e3 --target-mode clim_residual --lr 2e-3 --dropout 0.1 --d-model 64
fi

# Phase 3: capacity. No evidence so far that we are capacity-limited, so this
# mainly tests whether a bigger model overfits faster.
if [ "$PHASE" = "capacity" ] || [ "$PHASE" = "all" ]; then
  run sw_d32  --target-mode clim_residual --lr 1e-3 --dropout 0.1 --d-model 32
  run sw_d128 --target-mode clim_residual --lr 1e-3 --dropout 0.2 --d-model 128
fi

# Phase 4: seed replicates, for the ensemble and for a real noise estimate.
if [ "$PHASE" = "seeds" ] || [ "$PHASE" = "all" ]; then
  for seed in 2345 3456 4567; do
    run "sw_seed${seed}" --target-mode clim_residual --lr 1e-3 --dropout 0.1 \
      --d-model 64 --seed "${seed}"
  done
fi

echo
$PY scripts/compare_runs.py
