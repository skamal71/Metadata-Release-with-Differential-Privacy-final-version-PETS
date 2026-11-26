#!/usr/bin/env bash
# Decision-task, field, clipping-bias, gate, and calibration experiments.
# Settings come from prereg.py: confirm them with all authors BEFORE running on real data.
#   bash run_decision_experiments.sh
# Quick check first: DP_METADATA_SMOKE=1 bash run_decision_experiments.sh
set -euo pipefail
python() { python3 "$@"; }
export DP_CALIBRATION_SOURCE=gps DP_ALLOCATION=continuous
export DP_RESULTS_DIR=${DP_RESULTS_DIR:-evaluation_results/decision}
export PYTHONWARNINGS="ignore:Values in x were outside bounds:RuntimeWarning"
mkdir -p "$DP_RESULTS_DIR"

# Information-flow checks first: stop if the release interface is wrong.
python check_information_flow.py

# Block side from the measured spatial autocorrelation on SF (public), before any split.
DP_MECHANISM=gaussian python decision_experiments.py block-size
export DP_BLOCK=$(python3 -c "import json,os; print(json.load(open(os.path.join(os.environ['DP_RESULTS_DIR'],'exp_block_size_gaussian.json')))['recommended_block'])")
ALT_BLOCK=$(python3 -c "import json,os; print(json.load(open(os.path.join(os.environ['DP_RESULTS_DIR'],'exp_block_size_gaussian.json')))['alternative_block_for_sensitivity'])")
echo "block side from autocorrelation range: $DP_BLOCK"

for MECH in gaussian; do   # the paper uses the analytic Gaussian mechanism only
  export DP_MECHANISM=$MECH
  echo "================ $MECH ================"
  python decision_experiments.py clipping-bias
  python decision_experiments.py worked-example
  python decision_experiments.py heldout-calibration
  python decision_experiments.py fields
  python decision_experiments.py tasks
  python decision_experiments.py gate
  python decision_experiments.py gate-indomain
  python decision_experiments.py situations
  # Block-size sensitivity: the gate, in-domain gate and situations at the other feasible side
  ( export DP_BLOCK=$ALT_BLOCK DP_RESULTS_DIR="$DP_RESULTS_DIR/block_sensitivity_${ALT_BLOCK}x${ALT_BLOCK}"
    mkdir -p "$DP_RESULTS_DIR"
    python decision_experiments.py gate
    python decision_experiments.py gate-indomain
    python decision_experiments.py situations )
  python decision_experiments.py transfer-decomposition
  python decision_experiments.py remap
done
