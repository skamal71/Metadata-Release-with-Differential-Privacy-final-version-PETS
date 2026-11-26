# Sensitivity analysis: design and justification

All experiments use the analytic Gaussian mechanism under (ε, δ)-DP. Every value in the sensitivity grid (`prereg.py`, `run_sensitivity_grid.sh`) is fixed by a
derivation, a cited result, or a measurement on public data. None is tuned on Rome.
Numbers quoted below are computed by the code in this repository.

## 1. Total privacy budget: ε_total ∈ {0.375, 0.75, 1.5, 3, 6}

**Grid shape.** The grid is geometric, 1.5 · 2^j for j = −2, …, 2, centered on the reference
ε_total = 1.5. Noise scales are inversely proportional to the budget: for the analytic
Gaussian mechanism (Balle & Wang 2018), σ has no closed form, and the measured query-noise
ratios between consecutive grid points are 1.88–1.90. A geometric grid in ε is therefore an
approximately geometric grid in noise, whereas a linear grid would crowd the low-noise end.

**Range.** The grid spans a 16× range of noise. On public SF data, the resulting query-noise
standard deviation ranges from about half to about three times the spread of T across cells
within a regime (`exp_sensitivity_snr_all.csv`), i.e. from a query that barely
distinguishes cells to one that resolves them well.

**Split.** The query keeps the reference share ε_query = ε_total / 3 (= 0.5 of 1.5) at every
grid point, so the grid isolates the effect of the total budget. The effect of the split is
measured separately by the query–metadata frontier.

## 2. δ: δ ∈ {10⁻⁵, 10⁻⁷, 10⁻⁹}

**Values.** Dwork & Roth (2014, §2.3) note that δ on the order of 1/n permits catastrophic
failures and that δ should be smaller than the inverse of any polynomial in the number of
individuals n. With n ≈ 316 Rome taxis, the grid values are about n⁻², n⁻²·⁸, and n⁻³·⁶.

**One factor at a time.** δ enters the Gaussian calibration through a slowly varying term:
the classical bound σ ≥ Δ√(2 ln(1.25/δ))/ε (Dwork & Roth 2014, Thm. A.1) gives a √log(1/δ)
dependence. With the exact analytic calibration, the measured σ grows by 1.25× from 10⁻⁵ to
10⁻⁷ and by 1.47× to 10⁻⁹. Even the largest change is smaller than one step of the ε grid
(≈1.9×) and acts through the same channel (noise scale), so the ε grid brackets its effect.
δ is therefore varied one factor at a time at the primary ε_total and C rather than crossed
with the full grid.

## 3. Clipping bound: C ∈ {5} ∪ {SF quantiles at 0.25, 0.5, 0.75}

Bounding each contributor trades bias (contributions above C are cut) against noise
(sensitivity, and so the noise scale, grows linearly in C) (Amin et al. 2019). A good bound
therefore depends on the distribution of per-contributor contributions, and adaptive
clipping methods set the bound at a target quantile of that distribution (Andrew et al.
2021). The grid uses the 0.25, 0.5, and 0.75 quantiles of the per-taxi, per-cell
contribution distribution **on public SF data** (computed by
`decision_experiments.py sensitivity-values`), plus the primary C = 5. Because SF is public,
choosing C this way costs no privacy and uses no Rome data. The output also reports which SF
quantile the primary C = 5 corresponds to and the share clipped at each C.

**Regime cutoffs scale with C.** The regimes are defined by thresholds on the released Y.
Since T = Σ_a min(r_a, C) ≤ C · N, the cutoffs are multiplied by C/5 so that each regime
corresponds to the same contributor density at every C; the factor is exactly 1 at C = 5.

## 4. Task parameters

**Hotspot capacity k ∈ {10, 20, 40}** (2.5%, 5%, and 10% of the 400 public grid cells). The
analyst's capacity is a property of the task, not of the method, so results are reported as a
function of k across a factor of 2 on each side of the primary in log scale. k is a fixed
public count, not a share of occupied cells, which would depend on the protected data.

**Support threshold n.** n is the q-quantile of the contributor count N over occupied **SF**
cells, with q = 0.5 primary and q ∈ {0.25, 0.75} secondary. A binary decision is most
informative when its classes are balanced: the entropy of a Bernoulli(p) outcome,
−p log p − (1−p) log(1−p), is maximized at p = 1/2, and a threshold that nearly every cell
passes (or fails) tests nothing. The source median sets the public pass rate to about 1/2;
the 0.25 and 0.75 quantiles set it to about 3/4 and 1/4.

**Certification level.** A cell is certified when P(N ≥ n | release) ≥ c_FP / (c_FP + c_FN),
the Bayes-optimal decision rule for false-certification cost c_FP and false-rejection cost
c_FN. With the pre-registered equal costs this is 1/2.

## 5. Matched-spend comparison of fixed-cost and continuous allocation

To separate *how* the metadata budget is divided from *how much* is spent, continuous
allocation is re-solved in each regime with its budget set to the fixed-cost (knapsack)
design's actual spend s.

**Why this is the right comparison.** Every fixed-cost allocation with total cost s is a
feasible point of the continuous problem with budget s (it is a nonnegative vector whose
entries sum to s). The continuous optimum over that larger set therefore attains at least the
fixed-cost design's modeled utility: U_cont(s) ≥ U_fixed(s). The code checks this inequality
in every regime and setting (`matched_dominates_modeled`). Any difference in *realized*
accuracy at equal spend is then attributable to the shape of the allocation, not its size.

**Convergence evidence.** The comparison is only meaningful if the continuous optimizer finds
its optimum. In every setting, the optimizer's objective is compared with a brute-force
search over all allocations on a 40-step simplex grid (135,751 points; 12 steps in smoke
mode); the relative shortfall is reported in `exp_sensitivity_optimizer_all.csv` and should
be ≤ 0 (the optimizer refines beyond the grid's resolution).

## 6. Recalibration at every setting

Each grid setting re-fits the analyst model on SF at that setting's query-noise level and
re-selects all allocations on SF, before a single evaluation on
Rome. Composition across the query and the metadata fields is basic sequential composition,
which is conservative relative to tighter accountants for repeated Gaussian releases; the
component calibration (analytic Gaussian) and the composition rule are separate choices.

## References

- K. Amin, A. Kulesza, A. Muñoz Medina, S. Vassilvitskii. Bounding User Contributions: A
  Bias-Variance Trade-off in Differential Privacy. ICML 2019.
- G. Andrew, O. Thakkar, H. B. McMahan, S. Ramaswamy. Differentially Private Learning with
  Adaptive Clipping. NeurIPS 2021.
- B. Balle, Y.-X. Wang. Improving the Gaussian Mechanism for Differential Privacy: Analytical
  Calibration and Optimal Denoising. ICML 2018.
- C. Dwork, A. Roth. The Algorithmic Foundations of Differential Privacy. Foundations and
  Trends in Theoretical Computer Science 9(3–4), 2014.
