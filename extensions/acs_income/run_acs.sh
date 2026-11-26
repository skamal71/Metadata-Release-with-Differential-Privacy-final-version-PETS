#!/usr/bin/env bash
# ACS occupation-income experiment on the unchanged core pipeline (run from the repo root).
#   bash extensions/acs_income/run_acs.sh [--download] [--synthetic]
# Real data: Folktables downloads the 2018 1-year PUMS for CA and TX into data/acs (--download).
set -euo pipefail
EXTRA="$*"
OUT=evaluation_results/acs_income
run() { DP_MECHANISM=gaussian python -m extensions.acs_income.run "$@" $EXTRA; }

run dependence --out "$OUT"                              # decides the blocks
for step in heldout-calibration tasks gate gate-indomain situations no-information; do
  run "$step" --out "$OUT"
done

# Blocking sensitivity: the gate steps with the other blocking (as the mobility suite reruns
# them at the alternative block side). Written to its own directory.
USE=$(python -c "import json;print(json.load(open('$OUT/acs_dependence.json'))['use_clusters'])")
ALT=$([ "$USE" = "True" ] && echo single || echo clusters)
for step in gate gate-indomain situations; do
  run "$step" --out "$OUT/blocks_$ALT" --blocks "$ALT"
done
python -m extensions.acs_income.run relabel --out "$OUT"
echo "ACS results in $OUT (blocking sensitivity in $OUT/blocks_$ALT)"
