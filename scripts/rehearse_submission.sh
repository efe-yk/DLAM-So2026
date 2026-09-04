#!/usr/bin/env bash
# Rehearse the private evaluation using the public validation window.
#
# Extracts final_submission.zip into a clean directory, hands it only the three
# files the graders provide (renamed so nothing hints at their origin), and runs
# the documented command. This is the check that caught every packaging bug in
# this project: a missing module, an eagerly-unpickled booster, a statistics
# mismatch, and a bundled context that broke the rules. None were visible when
# running from the repository.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ARCHIVE="${1:-artifacts/final_submission.zip}"
WORK="${2:-$(mktemp -d)}"
DATA="$(pwd)/data"
PY="$(pwd)/.venv/bin/python"

rm -rf "$WORK" && mkdir -p "$WORK/submission" "$WORK/input" "$WORK/output"
unzip -oq "$ARCHIVE" -d "$WORK/submission"

# The private input directory holds train.csv, test_input.csv,
# forecast_index_test.csv and metadata.json. We stand the validation window in
# for the test one; train.csv is copied as-is, since it is the same file there.
cp "$DATA/train.csv"                       "$WORK/input/train.csv"
cp "$DATA/validation_input.csv"            "$WORK/input/test_input.csv"
cp "$DATA/forecast_index_validation.csv"   "$WORK/input/forecast_index_test.csv"
cp "$DATA/metadata.json"                   "$WORK/input/metadata.json"

echo "== archive =="
unzip -l "$ARCHIVE" | awk 'NR>3 && $4!="" && ($4 !~ /\// || $4 ~ /^src\/$/) {print "   "$4}'

echo
echo "== running the documented command, CPU only =="
cd "$WORK"
CUDA_VISIBLE_DEVICES="" "$PY" submission/predict.py \
    --input_dir "$WORK/input" \
    --output_file "$WORK/output/predictions.csv" \
    --checkpoint "$WORK/submission/checkpoint.pt"

echo
echo "== output =="
"$PY" - "$WORK/output/predictions.csv" "$DATA/forecast_index_validation.csv" <<'PYEOF'
import sys
import pandas as pd

pred = pd.read_csv(sys.argv[1])
index = pd.read_csv(sys.argv[2])

checks = {
    "columns": (list(pred.columns) == ["series_id", "timestamp", "prediction"], list(pred.columns)),
    "row count": (len(pred) == len(index), f"{len(pred)} / {len(index)}"),
    "no NaN": (pred["prediction"].notna().all(), int(pred["prediction"].isna().sum())),
    "no negatives": ((pred["prediction"] >= 0).all(), int((pred["prediction"] < 0).sum())),
}
key = ["series_id", "timestamp"]
merged = index[key].merge(pred, on=key, how="left")
checks["index match"] = (merged["prediction"].notna().all(),
                         f"{int(merged['prediction'].isna().sum())} unmatched")

for name, (ok, detail) in checks.items():
    print(f"   {'PASS' if ok else 'FAIL'}  {name:12s} {detail}")
if not all(ok for ok, _ in checks.values()):
    raise SystemExit("rehearsal failed")
print(f"\n   mean prediction {pred['prediction'].mean():.3f}")
PYEOF

echo
echo "== the archive reads nothing outside --input_dir =="
grep -nE "read_csv|open\(" "$WORK/submission/predict.py" | sed 's/^/   /'

echo
echo "rehearsal directory: $WORK"
