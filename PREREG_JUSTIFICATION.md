# Justification of every pre-registered setting

Every setting in `prereg.py`, the basis for its value, and where the corresponding
ablation is reported. Basis types: **Derivation** (follows mathematically from the
definitions), **Citation** (an established result or convention), **Measurement** (computed
from public SF data, or from an earlier run where stated), **Ablation** (the setting is
varied and every value is reported, so no single choice drives the conclusions).
No setting is tuned on Rome outcomes. All experiments use the analytic Gaussian mechanism
(Balle & Wang 2018) under (ε, δ)-DP. The sensitivity grid is detailed in
`SENSITIVITY_DESIGN.md`.

## Decision tasks

| Setting | Value | Basis | Justification | Ablation output |
|---|---|---|---|---|
| Hotspot capacity k | 20 (10, 40) | Ablation | A task parameter (analyst capacity), so results are reported across 2.5–10% of the 400 public grid cells. k is a fixed public count, not a share of occupied cells, which would depend on the protected data. | `exp_tasks` (settings k=10, k=40); `exp_sensitivity_setting_all` |
| Support threshold n | a share of the city's fleet: the SF median of N / F_SF (0.25, 0.75 quantiles); n_city = ⌈share × F_city⌉ | Derivation + Measurement | Binary entropy −p log p − (1−p) log(1−p) peaks at p = 1/2, so the share is set where half of occupied **SF** cells pass. It is a share rather than a count because the fleets differ in size: an absolute count (SF's median, 400) would exceed Rome's entire fleet and make the Rome task undefined. F is the published fleet size: SF counted from the public release; Rome ≈ 320 per the CRAWDAD roma/taxi description. No Rome data enter the threshold. | `exp_support_thresholds` |
| Certification cutoff | c_FP / (c_FP + c_FN) | Derivation | The Bayes-optimal decision rule for the stated error costs. | `exp_tasks_ablation` |
| Error costs c_FP : c_FN | 1 : 1 (2:1, 4:1) | Ablation | No practitioner cost ratio is available, so equal costs are an explicit benchmark, and asymmetric ratios are reported, each with its own Bayes cutoff (1/2, 2/3, 4/5). | `exp_tasks_ablation` (cost_ratio_FP_to_FN) |
| Clipping threshold τ | 0.5 (0.25, 0.75) | Ablation | 0.5 asks whether a majority of a cell's contributors exceed C; the other values bracket it. Clipping incidence is not removed mass, as the clipping-bias experiment shows. | `exp_tasks_ablation` (clipping_tau) |

## Benefit gate

| Setting | Value | Basis | Justification | Ablation output |
|---|---|---|---|---|
| Comparison | metadata vs. query-only at identical total budget | Derivation | The opportunity cost of metadata is the query accuracy it displaces; any other baseline would leave budget unused. | n/a |
| Minimum gain η | 5% relative (0, 2.5%, 10%) | Ablation | A gain must be practically meaningful, not merely positive. The decision and the target classification are recomputed at each η. | `exp_gate_eta_ablation` |
| Confidence | 0.95 family-wise; α = 0.05/4 per task | Derivation + Citation | Four accept decisions per repetition. By the Bonferroni inequality, P(any false acceptance) ≤ Σ α_task (Dunn 1961), so α_task = 0.0125 keeps the family-wise error at 5%. | n/a |
| Bootstrap replicates B | 2,000 | Citation + Derivation | Percentile intervals need on the order of a thousand or more replicates (Efron & Tibshirani 1993); at a 1.25% tail, B = 2,000 leaves 25 replicates beyond the bound (12 at B = 1,000). | n/a |
| Loss floor | 0.01 (hotspot, support, clipping) | Design choice | A numerical guard on the relative-gain denominator. When the query-only loss is below 0.01, the gate no longer tests a pure 5% relative improvement but an absolute one, a gain of at least 0.05 × 0.01 = 0.0005 in loss. | n/a |
| Loss-floor sensitivity | floors 0.005, 0.01, 0.02 | Ablation | The decision is recomputed at half and twice the primary floor from the same bootstrap draws, and the share of decisions whose query-only loss falls below the floor is reported. | `accept_floor_*` columns; `exp_gate_tradeoffs` |
| Monte Carlo stability | an independent replicate with 2× trials and 2× bootstrap draws | Derivation + Measurement | Doubling the trials halves the Monte Carlo variance, so a decision that flips under the replicate reflects simulation noise rather than signal; the agreement rate is reported, separately from the variation across splits. | `mc_decision_stable`; `exp_gate_tradeoffs` |
| Reporting of gate outcomes | acceptances with missed benefit, the smallest realized gain, and secondary-task costs | Design | Absence of harmful releases alone hides the cost of caution: the realized gain forgone in rejected-beneficial decisions, and the accuracy other tasks lose when budget goes to metadata, are reported alongside. The pooled decision counts reuse the same two datasets and are reported with their hierarchy (city setting, repetition, fold, task, noise trial). | `exp_gate_tradeoffs`; `exp_decision_hierarchy` |
| Candidates | continuous, fixed-cost, each single field | Design | The complete set of allocation designs studied in the paper; none is excluded. | `exp_gate_reps` |
| Discount grid w | 1, 0.75, 0.5, 0.25 | Ablation | A uniform grid over (0, 1] at resolution 1/4. w is **selected on the SF selection partition**, and target results are reported for every w. | `exp_tasks` (discount policies); `exp_gate_reps` |

## In-domain comparison (SF as both source and target)

| Setting | Value | Basis | Justification | Output |
|---|---|---|---|---|
| Design | the same gate, cross-fitted over SF spatial blocks | Derivation | Judging the gate on the blocks it decided on would be circular (it accepts *because* those blocks looked good). Cross-fitting decides on the other folds only and evaluates on the held-out fold, so every SF cell is judged by a gate that never saw it. | `exp_gate_indomain_folds` |
| Folds | 4, each decided with the usual 50 / 25 / 25 split of the remaining folds | Citation + Derivation | The same K as the Rome control (Hastie, Tibshirani & Friedman 2009, §7.10), with an identical decision procedure inside each fold. | `exp_gate_indomain_folds` |
| Situation parameters | identical to Rome: k = 20, the same n | Derivation | The held-out folds together cover the full SF grid, so each situation asks the same question in both cities. | `exp_situations_summary` |

## Splits and replication

| Setting | Value | Basis | Justification | Ablation output |
|---|---|---|---|---|
| Spatial block side | measured per task, capped at the largest feasible side (candidates 2, 4, 5, 10) | Measurement + Citation | Blocked cross-validation needs blocks larger than the range of spatial dependence (Roberts et al. 2017). For each task (estimation, support, clipping), the per-cell paired loss difference on SF has its regime means removed (blocking cannot remove a city-wide trend), and its range is the **largest lag with significant positive Moran's I** (Moran 1950; permutation tests). Testing each lag at 5% errs toward larger blocks. The side is the smallest candidate larger than the largest range, capped at the largest side leaving ≥ 4 validation blocks in both gates. That minimum is a **computational safeguard** against degenerate resampling, not a guarantee of interval validity; if the range exceeds it, the output says so. The other feasible side is run as a sensitivity analysis. | `exp_block_size_gaussian.json`; `block_sensitivity_*` |
| Regime cutoffs on the released Y | Dalenius-Hodges minimum-variance stratification of the source's released Y, three strata | Citation + Ablation | The analyst model and the allocation are fitted per regime of Y. The cutoffs are where the cumulative square root of the frequency reaches 1/3 and 2/3 of its total (Dalenius & Hodges 1959; Cochran 1977, Sec. 5A.7), on a histogram with the Freedman-Diaconis bin width (Freedman & Diaconis 1981), computed from the public source's released Y (20 query releases per occupied cell, as in calibration) under the runtime configuration, so each setting gets its own cutoffs. They replace fixed cutoffs (30, 200) that had no basis and that an ablation showed affected the query-only analyst (CORRECTIONS.md #12). The ablation over a single pooled regime, equal-frequency tertiles, and the original cutoffs is reported. | `exp_gate_frozen_policy_*` (privacy.regime_cutoffs); `diagnostics/run_regime_ablation.sh` |
| Split shares | 50 / 25 / 25 | Citation | The conventional training / validation / test proportions (Hastie, Tibshirani & Friedman 2009, §7.2). | n/a |
| Repetitions R | 20 | Derivation | The standard error of an acceptance rate is at most 0.5/√R: 0.112 at R = 20 (0.158 at R = 10). | n/a |
| Rome cross-fit folds | 4 | Citation + Derivation | K-fold cross-validation with K in the usual range (Hastie, Tibshirani & Friedman 2009, §7.10); with 16 blocks, K = 4 gives equal-size folds. | n/a |
| Noise trials per cell | 30 | Measurement (reported) + Derivation | Monte Carlo SE scales as 1/√trials. Every reported metric carries a bootstrap interval over trials, so the Monte Carlo error of each result is measured and shown rather than assumed. | `_lo` / `_hi` columns of every output |

## Transfer decomposition (descriptive)

| Setting | Value | Basis | Justification | Output |
|---|---|---|---|---|
| Rome component fits | held-out folds (primary); in-sample (secondary) | Derivation | Fitting Rome's components on the cells they are evaluated on can flatter the swaps, so each fold's swap uses a Rome model fitted on the other folds (the 4 cross-fit folds). The analysis is descriptive: the shares overlap and do not identify causal mechanisms. | `exp_transfer_decomposition` |
| Projection side effects | relative change overall and on the entries meant to stay as in SF | Measurement | Each hybrid covariance is projected to the nearest positive semidefinite matrix, which can alter entries beyond the intended swap; both changes are reported for every swap. | `projection_rel_change_max`, `unswapped_entries_rel_change_max` |

## Nonparametric remapping (robustness of the Gaussian analyst)

The deployed analyst approximates the posterior of (T, metadata) given the release as
Gaussian. The `remap` experiment estimates the Bayes remapping T̂(z) = argmin_a E[L(T, a) | Z = z]
with a nonparametric conditional-distribution estimate, on identical releases. It is a robustness comparison; k-NN estimates carry no finite-sample calibration or transfer guarantee.

| Setting | Value | Basis | Justification | Output |
|---|---|---|---|---|
| Estimator | k nearest calibration releases, same regime | Citation | k-NN regression is consistent for the conditional mean when k → ∞ and k/n → 0 (Stone 1977); the neighbors' empirical distribution gives the posterior mean (MSE-optimal), median (MAE-optimal), quantiles, and event probabilities. | `exp_remap_summary` |
| Distance | Euclidean on standardized (Y, released fields) | Citation | Features are in different units, so each is scaled by its calibration standard deviation (Hastie, Tibshirani & Friedman 2009). | n/a |
| k grid | 10, 20, 40, 80, 160 | Design + Ablation | A geometric grid spanning a 16× range; k is **selected on the SF selection partition**, never on the validation blocks or Rome. | `k_*` columns in `exp_remap_reps` |
| k per target | point, MSE, hotspot, interval, density, support, clipping | Citation + Derivation | The Bayes-optimal remapping depends on the loss, so k is chosen separately for each reported target: MAE for the median, MSE for the mean, regret for the hotspot ranking, and each decision's own loss (decision losses), and the interval score and log score (proper scoring rules for probabilistic forecasts; Gneiting & Raftery 2007). | `exp_remap_reps` |
| Interval | equal-tailed 5th–95th percentiles of the neighbors | Derivation | The central 90% interval of the estimated conditional distribution. | `exp_remap_summary` |
| Density for NLPD | Gaussian kernel, Silverman bandwidth | Citation | Rule-of-thumb bandwidth 0.9 · min(sd, IQR/1.34) · k^(−1/5) (Silverman 1986). | `exp_remap_summary` |
| Calibration draws | 20 per SF fitting cell | Inherited | The same number of simulated releases per cell as the Gaussian analyst's calibration, so both remappings see the same amount of source data. | n/a |
| No-remapping baseline | raw Y with its mechanism interval, at the full and the split query budget | Design | Tests whether remapping improves utility at all, separately for each query budget. | `exp_remap_summary` |

## Data and evaluation domain

| Setting | Value | Basis | Justification | Output |
|---|---|---|---|---|
| Observation window | fixed: Rome 2014-02-01 00:00 local; SF 2008-05-17 00:00 Pacific daylight time; 21 days | Derivation | The window must be a public constant: a start derived from the data lets one contributor shift every other contributor's slots, which breaks the sensitivity bound (verified, with a negative control, in `check_information_flow.py`). Both starts are local midnight on a Saturday, so the window holds exactly three of each weekday in both cities. | `coverage_and_sampling.txt` |
| Evaluation domain | all 400 public grid cells (primary); occupied cells (secondary) | Derivation | The release covers every public cell, so the analyst decides on every cell, including empty ones it could wrongly certify. Empty source cells also enter the analyst's calibration, since the analyst sees empty-cell releases. | `cells` column of every output |

## Budgets

| Setting | Value | Basis | Justification | Ablation output |
|---|---|---|---|---|
| Reference ε_total, ε_query | 1.5, 0.5 | Inherited + Ablation | The reference point of the originally submitted study, so results stay comparable. The split is varied by the frontier, and the total by the sensitivity grid. | budget frontier; `exp_sensitivity_setting_all` |
| Sensitivity grid (ε, δ, C) | see `SENSITIVITY_DESIGN.md` | Derivation + Citation + Measurement | Noise ≈ ∝ 1/ε (geometric grid); δ below inverse polynomials in n (Dwork & Roth 2014); C at public SF quantiles (Amin et al. 2019; Andrew et al. 2021). | `exp_sensitivity_*_all` |

## References

- K. Amin, A. Kulesza, A. Muñoz Medina, S. Vassilvitskii. Bounding User Contributions: A
  Bias-Variance Trade-off in Differential Privacy. ICML 2019.
- G. Andrew, O. Thakkar, H. B. McMahan, S. Ramaswamy. Differentially Private Learning with
  Adaptive Clipping. NeurIPS 2021.
- B. Balle, Y.-X. Wang. Improving the Gaussian Mechanism for Differential Privacy: Analytical
  Calibration and Optimal Denoising. ICML 2018.
- C. Dwork, A. Roth. The Algorithmic Foundations of Differential Privacy. Foundations and
  Trends in Theoretical Computer Science 9(3–4), 2014.
- O. J. Dunn. Multiple Comparisons Among Means. Journal of the American Statistical
  Association 56(293), 1961.
- B. Efron, R. J. Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993.
- T. Hastie, R. Tibshirani, J. Friedman. The Elements of Statistical Learning, 2nd ed.
  Springer, 2009.
- T. Gneiting, A. E. Raftery. Strictly Proper Scoring Rules, Prediction, and Estimation.
  Journal of the American Statistical Association 102(477), 2007.
- B. W. Silverman. Density Estimation for Statistics and Data Analysis. Chapman & Hall, 1986.
- C. J. Stone. Consistent Nonparametric Regression. The Annals of Statistics 5(4), 1977.
- P. A. P. Moran. Notes on Continuous Stochastic Phenomena. Biometrika 37(1/2), 1950.
- D. R. Roberts et al. Cross-validation strategies for data with temporal, spatial,
  hierarchical, or phylogenetic structure. Ecography 40(8), 2017.
