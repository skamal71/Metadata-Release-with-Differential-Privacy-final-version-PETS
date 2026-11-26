#!/usr/bin/env bash
# Full experiment set for one configuration.
#   bash run_pipeline.sh gps   continuous   # primary analysis
#   bash run_pipeline.sh gps   knapsack     # fixed-cost allocation, everything else identical
#   bash run_pipeline.sh trips continuous   # incompatible contribution definitions (appendix)
# Needs data/taxi_february.txt (Rome GPS); data/cabspotting/new_*.txt (SF GPS) for gps;
# data/sf_dataset.csv (SF trip file) for trips.
# Quick check first: DP_METADATA_SMOKE=1 bash run_pipeline.sh gps continuous
set -euo pipefail
python() { python3 "$@"; }
SOURCE=${1:-gps}; ALLOC=${2:-continuous}
export DP_CALIBRATION_SOURCE=$SOURCE DP_ALLOCATION=$ALLOC
export DP_RESULTS_DIR=${DP_RESULTS_DIR:-evaluation_results/${SOURCE}_${ALLOC}}
export PYTHONWARNINGS="ignore:Values in x were outside bounds:RuntimeWarning"
mkdir -p "$DP_RESULTS_DIR"
echo "== source=$SOURCE allocation=$ALLOC -> $DP_RESULTS_DIR"

# Steps that do not depend on the allocator run only once, in the continuous configuration.
PRIMARY=0; [ "$ALLOC" = "continuous" ] && PRIMARY=1

if [ "$SOURCE" = "gps" ] && [ "$PRIMARY" = "1" ]; then
  python mobility_data.py | tee "$DP_RESULTS_DIR/coverage_and_sampling.txt"
fi

for MECH in gaussian; do   # the paper uses the analytic Gaussian mechanism only
  export DP_MECHANISM=$MECH
  echo "================ $MECH ================"
  # Allocation-dependent experiments (run for every configuration)
  python dp_metadata_pipeline.py                      # framework_summary, scalability
  python budget_frontier.py --mechanism $MECH --out-dir "$DP_RESULTS_DIR"
  python budget_reallocation.py
  python cross_city_calibration.py
  python privacy_loss_diagnostics.py
  python analysis_experiments.py in-domain --trials 30 --folds 5
  python analysis_experiments.py validation-guard --splits 5 --val-trials 20 --trials 30
  if [ "$PRIMARY" = "1" ]; then
    # Allocation-independent experiments
    python analysis_experiments.py contrib-summary
    python analysis_experiments.py link-shift
    python allocation_diagnostics.py                  # full covariance vs CI special case
    python misleading_metadata.py
    python misleading_metadata.py fragility
    python analysis_experiments.py kappa
    python analysis_experiments.py kappa --calibration-city rome
    python analysis_experiments.py residual-bootstrap --boot 1000
    python analysis_experiments.py fixed-allocation --trials 30 --folds 5 --all-subsets
  fi
done


if [ "${DP_METADATA_SMOKE:-0}" = "1" ]; then echo "smoke run complete (assets skipped)"; exit 0; fi
python generate_budget_frontier_assets.py --results-dir "$DP_RESULTS_DIR" --out-dir "paper_assets/${SOURCE}_${ALLOC}/budget_frontier"
if [ "$PRIMARY" = "1" ]; then
  python generate_paper_assets.py --results-root "$DP_RESULTS_DIR" --out "paper_assets/${SOURCE}_${ALLOC}"
  if [ "$SOURCE" = "gps" ]; then
    python analyst_model_mismatch_stress_test.py --out-dir "$DP_RESULTS_DIR" --max-mismatch 4.5
  fi
fi
