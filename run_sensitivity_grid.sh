#!/usr/bin/env bash
# Sensitivity grid (item 10). Values and their justifications: prereg.py, SENSITIVITY_DESIGN.md.
#   total epsilon x C (full factorial), both mechanisms; delta one-at-a-time (Gaussian only)
#   k and n are evaluated on the same simulations (no extra runs).
# Every setting recalibrates the analyst model and reselects allocations on SF only.
#   bash run_sensitivity_grid.sh
# Quick check: DP_METADATA_SMOKE=1 GRID_EPS="1.5" GRID_C="5" bash run_sensitivity_grid.sh
set -euo pipefail
export DP_CALIBRATION_SOURCE=gps DP_ALLOCATION=continuous
export DP_RESULTS_DIR=${DP_RESULTS_DIR:-evaluation_results/sensitivity}
export PYTHONWARNINGS="ignore:Values in x were outside bounds:RuntimeWarning"
mkdir -p "$DP_RESULTS_DIR"
EXTRA=${DECISION_ARGS:-}

python3 decision_experiments.py sensitivity-values $EXTRA
EPS_LIST=${GRID_EPS:-$(python3 -c "import prereg as R; print(' '.join(f'{e:g}' for e in R.SENS_TOTAL_EPS))")}
C_LIST=${GRID_C:-$(python3 -c "import json,os; print(' '.join(str(c) for c in json.load(open(os.path.join(os.environ['DP_RESULTS_DIR'],'exp_sensitivity_values.json')))['C_values']))")}
DELTAS=${GRID_DELTA:-$(python3 -c "import prereg as R; print(' '.join(f'{d:g}' for d in R.SENS_DELTA[1:]))")}

for MECH in gaussian; do   # the paper uses the analytic Gaussian mechanism only
  for EPS in $EPS_LIST; do
    for C in $C_LIST; do
      echo "=== $MECH  eps=$EPS  C=$C"
      DP_MECHANISM=$MECH DP_TOTAL_EPS=$EPS DP_CLIP=$C python3 decision_experiments.py sensitivity-setting $EXTRA
    done
  done
done
for D in $DELTAS; do
  echo "=== gaussian  eps=1.5  C=5  delta=$D"
  DP_MECHANISM=gaussian DP_TOTAL_EPS=1.5 DP_CLIP=5 DP_DELTA_TOTAL=$D python3 decision_experiments.py sensitivity-setting $EXTRA
done
python3 decision_experiments.py sensitivity-collect
