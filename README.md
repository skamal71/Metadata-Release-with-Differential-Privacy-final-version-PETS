# Metadata Release with Differential Privacy

Differentially private (DP) systems often return context alongside a noisy answer. When that context depends on the protected data (for example, how many contributions were clipped or how many entities a group contains), it must itself be privatized, and it consumes privacy budget.

This repository implements a framework that releases such **data-aware metadata** as separately randomized mechanisms sharing one global budget with the primary query, allocates the budget across metadata fields, decides with a **benefit gate** whether releasing metadata is worth its budget for a given analyst task, and evaluates the decision on held-out data.

The paper uses the analytic Gaussian mechanism ((ε, δ)-DP; Balle & Wang 2018) throughout. It has two workloads:

- **Mobility**: calibrated on public San Francisco taxi GPS traces, evaluated on Rome taxi GPS
  traces (20 × 20 grid cells).
- **Occupation income**: 2018 American Community Survey (ACS) microdata, calibrated on
  California and evaluated on Texas, with occupations as groups (`extensions/acs_income/`).

The code still contains a Laplace instantiation (`DP_MECHANISM=laplace`); the paper does not use
it, and every run script sets `gaussian`.

---

## Repository contents

### Core pipeline

| File | Purpose |
|---|---|
| `dp_metadata_pipeline.py` | Core library: DP mechanisms, metadata fields and their sensitivities, regime cutoffs (Dalenius-Hodges rule on the public source), public calibration of the analyst model, continuous and fixed-cost (knapsack) budget allocation, analyst posterior, scalability test |
| `mobility_data.py` | GPS preprocessing for both cities: slot-based contributions, fixed observation window, public bounding boxes; coverage and sampling-completeness report |
| `prereg.py` | Pre-registered settings (budgets, task parameters, gate thresholds, Bonferroni level, bootstrap size, spatial splits), fixed before running |
| `decision_experiments.py` | The four analyst tasks (estimation, hotspots, support, clipping incidence) against baselines at identical total budget; per-field analysis; clipping count vs. clipping bias; benefit gate with separate fit/select/validate partitions and a hashed frozen configuration; situations; held-out calibration; worked example; transfer decomposition; nonparametric remapping; spatial block size; sensitivity grid. Run with `-h` for details |
| `release_interface.py` | The release rule: every public group is released; field selection uses only the released query and the public allocation table; a frozen configuration is refused unless its recorded privacy settings equal the runtime's |
| `release_testing.py` | Seeded and overridable releases for simulation and tests only; the release interface does not import it |
| `check_information_flow.py` | Implementation checks of the release's information flow, privacy accounting, and analytic Gaussian calibration |
| `analysis_experiments.py` | Further analyses as subcommands (`contrib-summary`, `link-shift`, `in-domain`, `fixed-allocation`, `residual-bootstrap`, and others). Run with `-h` for details |
| `budget_frontier.py`, `generate_budget_frontier_assets.py` | Query–metadata budget frontier and its tables and figures |
| `allocation_diagnostics.py` | Full-covariance versus conditional-independence allocation; residual correlations |
| `privacy_loss_diagnostics.py` | Empirical privacy-loss distributions (implementation checks) |
| `cross_city_calibration.py` | Information-utility transfer across cities |
| `budget_reallocation.py`, `misleading_metadata.py` | Reference split vs. the whole budget on the query; isolated-field misleadingness. Inputs to `generate_paper_assets.py` |
| `analyst_model_mismatch_stress_test.py` | Controlled synthetic analyst-model mismatch experiment (no data needed) |
| `generate_paper_assets.py`, `summarize_slot_ablation.py` | Tables, figures, and number macros from experiment outputs; the slot-length ablation table |

### Run scripts

| Script | What it runs |
|---|---|
| `run_decision_experiments.sh` | Information-flow checks, spatial block size, then every decision-task experiment (Section 5 and most appendices), including the block-size sensitivity run |
| `run_pipeline.sh` | Coverage, budget frontier, allocation and privacy-loss diagnostics, scalability, and further analyses for one configuration |
| `run_sensitivity_grid.sh` | Sensitivity grid: total ε × C, and δ one at a time; recalibrates and reselects on San Francisco at every setting |
| `run_slot_ablation.sh` | Slot-length ablation |
| `extensions/acs_income/run_acs.sh` | The occupation-income workload |
| `diagnostics/run_regime_ablation.sh` | Regime-rule ablation, both workloads |

### Extensions, diagnostics, and documentation

| Path | Contents |
|---|---|
| `extensions/acs_income/` | The ACS occupation-income workload; see its `README.md` and `PREREG_ACS.md` |
| `diagnostics/` | No-information baseline, paired intervals, regime ablation and transfer, gate-reliability simulation, two appendix figures; see its `README.md` and `PREREG_GATE_RELIABILITY.md` |
| `INFORMATION_FLOW.md` | What is public, what touches the target, what is released, and when the gate runs |
| `PREREG_JUSTIFICATION.md` | Every pre-registered setting with its basis (derivation, citation, measurement, or ablation) |
| `SENSITIVITY_DESIGN.md` | The basis of every value in the sensitivity grid |
| `CORRECTIONS.md` | Defects found after the first confirmatory run, their effects, and their corrections |

---

## Requirements

- Python 3.9 or later (the results in the paper were produced with Python 3.9.6)
- The packages in `requirements.txt`, pinned to the versions used for the paper. `folktables` is
  needed only for the ACS workload; `mpmath` only for the high-precision calibration check.

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

---

## Data

The datasets are **not redistributed** in this repository. Download them from their providers and place them as shown below.

| Role | Dataset | Source |
|---|---|---|
| Mobility, evaluation (protected target) | CRAWDAD `roma/taxi` (v. 2014-07-17): GPS traces of about 320 taxis in Rome, February 2014, one fix about every 7 s. DOI [10.15783/C7QC7M](https://doi.org/10.15783/C7QC7M) | <https://ieee-dataport.org/open-access/crawdad-romataxi> |
| Mobility, public calibration | CRAWDAD `epfl/mobility` (v. 2009-02-24): Cabspotting GPS traces of 536 taxis in San Francisco, May–June 2008 | <https://ieee-dataport.org/open-access/crawdad-epflmobility> |
| Occupation income | 2018 ACS 1-year person-level PUMS, California (calibration) and Texas (evaluation), via Folktables (Ding et al. 2021) | downloaded by `run_acs.sh --download` |
| Occupation income, public population sizes | Census table B00001 (unweighted sample count of the population), 2018 ACS 1-year | fetched by `python -m extensions.acs_income.public_reference --fetch` (Census Data API; set `CENSUS_API_KEY` if the API asks for a key) |

Both CRAWDAD datasets are open access on IEEE DataPort (a free account is required to
download). Please follow the providers' terms of use, which ask users not to attempt to identify
individuals in the traces.

Expected layout:

```
data/
├── taxi_february.txt          # Rome: the trace file from taxi_february.tar.gz, as downloaded
│                              # (format: DRIVER_ID;TIMESTAMP;POINT(lat lon))
├── cabspotting/               # San Francisco: extracted cabspottingdata.tar.gz
│   ├── new_abboip.txt         # (the folder may also keep its original name, cabspottingdata/)
│   └── ...                    # one file per cab: "lat lon occupancy unix_time"
└── acs/                       # written by the ACS download and the B00001 fetch
```

Check the mobility files after downloading: `wc -l data/taxi_february.txt` should report
21,817,851 lines, and `ls data/cabspotting/new_*.txt | wc -l` should report 536. Other
locations can be set with `DP_ROME_PATH` and `DP_SF_PATH` (`DP_SF_RAW_DIR` for
`mobility_data.py` run on its own). On first use, `mobility_data.py` parses the raw traces and
writes a cache (`.gps_pings_*.npz`) next to each source; later runs reuse it.

---

## Quick checks (no data needed)

```bash
python3 check_information_flow.py                    # release information flow and privacy checks
python3 extensions/acs_income/check_acs.py           # ACS-specific logic, synthetic data
DP_METADATA_SMOKE=1 bash extensions/acs_income/run_acs.sh --synthetic   # whole ACS sequence, synthetic data
```

With the mobility data in place, smoke mode runs every step with very few trials:

```bash
DP_METADATA_SMOKE=1 bash run_decision_experiments.sh
DP_METADATA_SMOKE=1 bash run_pipeline.sh gps continuous
```

---

## Reproducing the paper

All experiments are seeded. The continuous budget optimizer first searches a fixed grid over the
budget simplex and then refines locally (SLSQP), so its choice of allocation does not depend on
the SciPy version; with the pinned versions, reruns reproduce the reported numbers exactly.
Run from the repository root, in this order:

```bash
# 1. Mobility: decision tasks, benefit gate, situations, calibration and transfer (Section 5)
bash run_decision_experiments.sh

# 2. Mobility: coverage, budget frontier, diagnostics, scalability; then fixed-cost allocation
bash run_pipeline.sh gps continuous
bash run_pipeline.sh gps knapsack

# 3. Robustness: sensitivity grid and slot-length ablation
bash run_sensitivity_grid.sh
bash run_slot_ablation.sh

# 4. Occupation income (ACS)
python -m extensions.acs_income.public_reference --fetch
bash extensions/acs_income/run_acs.sh --download

# 5. Diagnostics: no-information baseline, paired intervals, regime ablation and transfer,
#    gate reliability, appendix figures (commands in diagnostics/README.md)
```

Results go to `evaluation_results/` and generated tables and figures to `paper_assets/` and
`fig/`. A full mobility configuration takes a few hours on a laptop; the sensitivity grid and the
slot ablation take several more.

### Where each result comes from

Output files end in `_gaussian`. `decision/` is `evaluation_results/decision/`.

| Paper result | Command | Output |
|---|---|---|
| Setup: coverage, contributions per taxi-cell | `mobility_data.py`; `analysis_experiments.py contrib-summary` (step 2) | `gps_continuous/coverage_and_sampling.txt`, `exp_contrib_summary_*` |
| Setup: spatial block size | `decision_experiments.py block-size` (step 1) | `decision/exp_block_size_*.json` |
| Setup: regime cutoffs | derived when the public source loads; recorded in every frozen configuration | `decision/exp_gate_frozen_policy_rep*_*.json` (`privacy.regime_cutoffs`); `acs_income/acs_manifest.json` |
| Performance in each situation (Section 5.2) | `decision_experiments.py situations`, `gate`, `gate-indomain` (step 1); `run_acs.sh` (step 4); `diagnostics/paired_intervals.py` | `decision/exp_situations_*`, `exp_gate_*`, `exp_paired_intervals_*`; same names in `acs_income/` |
| Why metadata helps for some questions (Section 5.3); Field Analysis; Clipping Count versus Clipping Bias | `decision_experiments.py tasks`, `fields`, `clipping-bias` (step 1) | `decision/exp_tasks_*`, `exp_fields_*`, `exp_clipping_bias_*` |
| Why calibration degrades under transfer (Section 5.4); Transfer Decomposition | `decision_experiments.py heldout-calibration`, `transfer-decomposition` (step 1); `cross_city_calibration.py` (step 2) | `decision/exp_heldout_calibration_*`, `exp_transfer_*`; `gps_continuous/cross_city_calibration_summary_*` |
| Robustness: gate safeguards and block size | `decision_experiments.py gate` and the 2 × 2 rerun (step 1) | `decision/exp_gate_reps_*`, `exp_gate_eta_ablation_*`, `decision/block_sensitivity_2x2/` |
| Robustness: budget, δ, clipping bound | `run_sensitivity_grid.sh` (step 3) | `evaluation_results/sensitivity/` |
| Robustness: decision costs and thresholds | `decision_experiments.py tasks` (step 1) | `decision/exp_tasks_ablation_*` |
| Slot-Length Ablation | `run_slot_ablation.sh` (step 3) | `evaluation_results/slot_ablation/slot_ablation_summary_*` |
| Nonparametric Remapping | `decision_experiments.py remap` (step 1) | `decision/exp_remap_*` |
| Query–Metadata Budget Frontier and Information Utility | `budget_frontier.py`, `generate_budget_frontier_assets.py`, `generate_paper_assets.py` (step 2) | `gps_continuous/budget_frontier_*`; `paper_assets/gps_continuous/` |
| Information Flow and Implementation Checks; Analytic Gaussian Verification | `check_information_flow.py` (step 1); `privacy_loss_diagnostics.py`, scalability in `dp_metadata_pipeline.py` (step 2) | `decision/exp_information_flow_check.txt`; `gps_continuous/privacy_loss_*`, `scalability_results_*` |
| Fixed-Cost Allocation | `decision_experiments.py tasks` (step 1); `run_pipeline.sh gps knapsack` (step 2) | `decision/exp_tasks_*` (`knapsack` rows); `evaluation_results/gps_knapsack/` |
| Experimental Protocol and Pre-Registered Settings | — | `prereg.py`, `PREREG_JUSTIFICATION.md`, `extensions/acs_income/prereg_acs.py` |
| Reliability of the Gate's Confidence Bound | `diagnostics/gate_block_losses.py`, `gate_reliability_sim.py`, `plot_gate_reliability.py` (step 5) | `evaluation_results/gate_reliability/`; `fig/gate_reliability.pdf` |
| Which Candidates the Gate Selected | `decision_experiments.py gate`, `gate-indomain` (step 1); `run_acs.sh` (step 4) | `decision/exp_gate_reps_*`, `exp_gate_indomain_folds_*` |
| Regime Boundaries | `diagnostics/run_regime_ablation.sh` (step 5) | `evaluation_results/regime_ablation/regime_ablation_summary.csv` |
| Regime Transfer Diagnostic | `diagnostics/regime_transfer_diagnostic.py`, `plot_clipping_transfer.py` (step 5) | `evaluation_results/regime_transfer/`; `fig/clipping_transfer.pdf` |
| Decisions Against the No-Information Baseline | `diagnostics/no_information_mobility.py` (step 5); `run_acs.sh` (step 4) | `decision/exp_no_information_*`; `acs_income/exp_no_information_*` |
| A Non-Geospatial Workload: Occupation Income | `run_acs.sh` (step 4) | `evaluation_results/acs_income/` |
| Dependence Among Fields | `allocation_diagnostics.py`, `analysis_experiments.py residual-bootstrap` (step 2) | `gps_continuous/allocation_diagnostics_*`, `exp_residual_bootstrap_*` |
| A Worked Example of the Analyst's Computation | `decision_experiments.py worked-example` (step 1) | `decision/exp_worked_example_*.json` |

---

## Configuration

All scripts read their settings from environment variables; the run scripts set the ones they
need.

| Variable | Default | Meaning |
|---|---|---|
| `DP_MECHANISM` | `gaussian` | `gaussian` (analytic Gaussian, (ε, δ)-DP; used in the paper) or `laplace` (not used) |
| `DP_TOTAL_EPS` | `1.5` | Total budget; the query gets one third (0.5 of 1.5), the metadata the rest |
| `DP_DELTA_TOTAL` | `1e-5` | Total δ, divided across releases in proportion to ε |
| `DP_CLIP` | `5.0` | Contribution clipping bound C (mobility) |
| `DP_ALLOCATION` | `continuous` | `continuous` or `knapsack` (fixed per-field costs, same objective) |
| `DP_BLOCK` | `5` (the run script sets the measured value, 4) | Side of the spatial blocks used for splits and the block bootstrap |
| `DP_CALIBRATION_SOURCE` | `gps` | `gps`: SF GPS traces with slot-based contributions. `trips`: a trip-level SF file (not used in the paper) |
| `DP_RESULTS_DIR` | `evaluation_results` | Output directory |
| `DP_SLOT_MIN` | `5` | Slot length in minutes for the contribution unit |
| `DP_WINDOW_DAYS` | `21` | Observation window from the first day of each dataset |
| `DP_SF_PATH`, `DP_ROME_PATH` | `data/cabspotting`, `data/taxi_february.txt` | Locations of the mobility data |
| `DP_BBOX_ROME`, `DP_BBOX_SF` | see `mobility_data.py` | Public bounding boxes as `lat_min,lat_max,lon_min,lon_max` |
| `DP_METADATA_SMOKE` | `0` | `1` runs every step with minimal trials |

---

## Privacy scope

The privacy unit is **one entity's contribution to one group** under add/remove adjacency: one
taxi's contribution to one grid cell (mobility), one person's income in their occupation (ACS).
Within a group, the query and the metadata fields compose sequentially within the budget
(ε_total, δ_total). Groups are disjoint, so the whole release is (ε_total, δ_total)-DP for that
unit by parallel composition. The guarantee is not trajectory-level: a taxi that contributes to
k cells has guarantee kε_total. A frozen configuration is used only if its recorded privacy
settings (mechanism, budgets, δ, C, sensitivities, regime cutoffs) equal the runtime's. The
empirical privacy-loss diagnostics are implementation checks, not proofs; the guarantees follow
from the mechanism calibration and the composition arguments in the paper. Calibration uses only
the public source (San Francisco, California); target-fitted models appear only in explicitly
labeled evaluation-only diagnostics.

---

## Citation

If you use this code, please cite the paper (citation to be added upon publication).

## License

The code is released under the MIT License (see `LICENSE`). The datasets are subject to their
providers' terms and are not covered by this license.
