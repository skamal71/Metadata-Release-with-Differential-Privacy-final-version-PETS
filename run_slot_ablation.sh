#!/usr/bin/env bash
# Slot-length ablation (primary: 5 min). C stays at 5 unless ABL_CS is set.
#   bash run_slot_ablation.sh
#   ABL_SLOTS="5" ABL_CS="2 5 10 20" bash run_slot_ablation.sh      # optional C sensitivity
set -euo pipefail
python() { python3 "$@"; }
export DP_CALIBRATION_SOURCE=gps DP_ALLOCATION=continuous
export PYTHONWARNINGS="ignore:Values in x were outside bounds:RuntimeWarning"
SLOTS=${ABL_SLOTS:-"1 2 5 10 15 30"}
CS=${ABL_CS:-"5"}
MECHS=${ABL_MECHS:-"gaussian"}
ROOT=${ABL_ROOT:-evaluation_results/slot_ablation}
for S in $SLOTS; do
  for CC in $CS; do
    export DP_SLOT_MIN=$S DP_CLIP=$CC DP_RESULTS_DIR="$ROOT/slot${S}_C${CC}"
    mkdir -p "$DP_RESULTS_DIR"
    for MECH in $MECHS; do
      export DP_MECHANISM=$MECH
      echo "======== slot=$S C=$CC $MECH ========"
      python analysis_experiments.py contrib-summary
      python analysis_experiments.py link-shift
      python analysis_experiments.py in-domain --trials 20 --folds 5
      python budget_frontier.py --mechanism $MECH --query-budgets 0.5 1.5 --trials 30 --out-dir "$DP_RESULTS_DIR"
    done
  done
done
python summarize_slot_ablation.py --root "$ROOT"
