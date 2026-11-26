"""Pre-registered settings for the decision-task, field, gate, and calibration experiments.

DRAFT FOR AUTHOR SIGN-OFF. Every threshold below must be agreed by all authors and
frozen BEFORE any experiment in decision_experiments.py is run on real data, so that
no setting is chosen after seeing results. Record the agreement (date, commit hash)
in the paper's protocol appendix. Changing a value after results exist must be
disclosed as a deviation.

Nothing here is tuned on Rome. Values are either domain conventions or properties of
the public San Francisco data.
"""

import os as _os

# ---------------------------------------------------------------------------
# Running example (item 1)
#   Analyst:   a city transportation analyst working from the released mobility map.
#   Decisions: (a) which k cells to prioritize for further mobility analysis
#                  (hotspot selection on the clipped target T), and
#              (b) whether each cell has enough distinct contributors to be reported
#                  or analyzed on its own (contributor support, N >= n).
#   Correct:   (a) the selected cells are the true top-k by T;
#              (b) a cell is certified exactly when its true N >= n.
#   Why errors matter: (a) analysis effort goes to cells that are not hotspots;
#              (b) a false certification reports a cell with too few contributors,
#                  a false rejection discards a usable cell.
# ---------------------------------------------------------------------------

# Hotspot selection: k as a share of occupied cells is avoided on purpose (it would
# depend on the protected data); k is a fixed public count.
HOTSPOT_K_PRIMARY = 20
HOTSPOT_K_SECONDARY = (10, 40)

# Contributor support: a cell is supported if at least n distinct taxis contributed.
# n is set by a RULE on the public source, never on Rome: n = the q-quantile of the
# contributor count N over occupied SF cells. A binary decision is most informative when
# its classes are balanced (the entropy of a Bernoulli(p) outcome peaks at p = 1/2), and
# it is uninformative when nearly every cell passes or fails; the SF median puts the
# threshold where about half of public cells pass. Secondary quantiles bracket it.
#
# The requirement is expressed as a SHARE OF THE CITY'S FLEET, because the fleets differ
# in size (an absolute count such as SF's median N = 400 exceeds Rome's entire fleet,
# which would make the Rome task undefined). The share is the q-quantile of N / F_SF over
# occupied SF cells; each city's threshold is n = ceil(share * F_city), with F the
# PUBLISHED fleet size: SF = the number of cabs in the public Cabspotting release (counted
# from the files); Rome = about 320 taxis per the CRAWDAD roma/taxi dataset description.
# No Rome data enter the threshold.
SUPPORT_N_QUANTILE_PRIMARY = 0.5
SUPPORT_N_QUANTILES_SECONDARY = (0.25, 0.75)
ROME_FLEET_PUBLISHED = 320
# Filled at run time from SF (public); placeholders until then.
SF_FLEET = None
SUPPORT_SHARE_PRIMARY = None
SUPPORT_SHARE_SECONDARY = ()
# Certify a cell when the posterior probability P(N >= n | release) >= this level.
SUPPORT_CERTIFY_PROB = 0.5
# Decision loss = (COST_FP * false certifications + COST_FN * false rejections) / cells.
SUPPORT_COST_FP = 1.0
SUPPORT_COST_FN = 1.0

# Clipping incidence: does a majority of a cell's contributors exceed C?  (K > TAU * N)
# This is incidence, not removed mass or bias (see the clipping-bias experiment).
CLIPPING_TAU = 0.5
CLIPPING_CERTIFY_PROB = 0.5      # equal costs -> Bayes threshold 1/2
CLIPPING_COST_FP = 1.0
CLIPPING_COST_FN = 1.0

# Discounted metadata update (item 11): the analyst inflates the metadata noise
# variance by 1/w in post-processing (release noise and accounting are unchanged).
# w = 1 is the fitted model as-is; the gate may select w on the SF selection partition.
METADATA_DISCOUNTS = (1.0, 0.75, 0.5, 0.25)

# ---------------------------------------------------------------------------
# Benefit gate (item 5)
#   D_t = loss_t(query-only) - loss_t(query+metadata), at IDENTICAL total budget:
#   query-only spends the whole budget on the query (the opportunity-cost baseline).
#   Release metadata for task t only if the one-sided lower confidence bound of the
#   RELATIVE gain D_t / loss_t(query-only) exceeds ETA[t].
# ---------------------------------------------------------------------------
GATE_ETA = {
    "estimation": 0.05,   # 5% lower MAE of T
    "hotspot": 0.05,      # 5% lower top-k regret
    "support": 0.05,      # 5% lower support decision loss
    "clipping": 0.05,     # 5% lower clipping-incidence decision loss
}
# Floor on the query-only loss in the relative-gain denominator, so a tiny absolute
# difference on a near-zero loss cannot read as a huge relative gain or loss
# (e.g. top-k regret of exactly 0 in a small validation partition).
GATE_LOSS_FLOOR = {"estimation": 1e-6, "hotspot": 0.01, "support": 0.01, "clipping": 0.01}
# Family-wise level 0.95 over the four task decisions made in each repetition. By the
# Bonferroni inequality, P(any false acceptance) <= sum of per-task levels, so each task's
# one-sided lower bound uses alpha = 0.05 / 4 = 0.0125.
GATE_CONFIDENCE = 0.95
# Percentile bootstrap (Efron & Tibshirani 1993). The Bonferroni tail is 1.25%, so with
# B = 2000 the lower bound rests on 25 tail replicates (12 with B = 1000).
GATE_BOOTSTRAP = 2000
# Candidate metadata allocations the gate may select among (selected on the
# selection partition, never on the validation partition).
GATE_CANDIDATES = ("continuous", "knapsack", "single:tau_count", "single:tau_group_count",
                   "single:tau_sens", "single:tau_row_contrib")

# ---------------------------------------------------------------------------
# Separate fitting / selection / validation (item 7)
#   Spatially blocked splits: the 20x20 grid is cut into BLOCK x BLOCK blocks of
#   cells; whole blocks are assigned to partitions, so neighboring cells never sit
#   on both sides of a split. The maps aggregate 21 days, so there are no daily maps
#   to keep together.
# ---------------------------------------------------------------------------
# Block side is set by `decision_experiments.py block-size` from the measured range of
# spatial autocorrelation on SF (blocked cross-validation needs blocks larger than that
# range: Roberts et al. 2017). Candidates are the divisors of 20 in {2, 4, 5, 10}.
BLOCK = int(_os.environ.get("DP_BLOCK", "5"))
# The conventional training / validation / test proportions (Hastie, Tibshirani &
# Friedman 2009, Sec. 7.2).
SPLIT_SHARES = (0.5, 0.25, 0.25)
# The standard error of an acceptance rate over R repetitions is at most 0.5 / sqrt(R):
# R = 20 bounds it at 0.112 (R = 10 would give 0.158).
SPLIT_REPETITIONS = 20
# In-domain Rome control: K-fold cross-fitting with K = 4 splits the blocks into equal
# folds; K in the usual 4-10 range (Hastie, Tibshirani & Friedman 2009, Sec. 7.10).
CROSSFIT_FOLDS = 4

# Ablations of judgment-based settings, computed on the same simulations.
ABLATION_COST_RATIOS = (1.0, 2.0, 4.0)      # c_FP / c_FN; Bayes cutoffs 1/2, 2/3, 4/5
ABLATION_TAU = (0.25, 0.5, 0.75)            # clipping-incidence threshold
ABLATION_ETA = (0.0, 0.025, 0.05, 0.10)     # gate minimum relative gain
# Loss floor: below the floor the gate tests an absolute rather than a relative gain, so the
# decision is recomputed at half and twice the primary floor from the same bootstrap draws.
ABLATION_LOSS_FLOOR = (0.005, 0.01, 0.02)
# Monte Carlo stability of gate decisions: each validation decision is repeated with an
# independent noise replicate using this many times the trials and bootstrap draws.
# Doubling halves the Monte Carlo variance, so a decision that flips was a simulation artifact.
MC_STABILITY_FACTOR = 2

# ---------------------------------------------------------------------------
# Budgets (unchanged from the main analysis)
# ---------------------------------------------------------------------------
TOTAL_BUDGET = float(_os.environ.get("DP_TOTAL_EPS", "1.5"))
QUERY_BUDGET = TOTAL_BUDGET / 3.0          # reference share 0.5 / 1.5
METADATA_BUDGET = TOTAL_BUDGET - QUERY_BUDGET

# ---------------------------------------------------------------------------
# Sensitivity grid (item 10). Justifications are in SENSITIVITY_DESIGN.md.
# ---------------------------------------------------------------------------
# Total epsilon: geometric grid 1.5 * 2^j, j = -2..2. Analytic Gaussian noise scales
# approximately as 1/epsilon (measured: x1.88-1.90 per step), so the grid is approximately
# geometric in noise.
SENS_TOTAL_EPS = (0.375, 0.75, 1.5, 3.0, 6.0)
# delta: Dwork & Roth (2014) require delta below the inverse of any
# polynomial in the number of individuals; with n ~ 316 Rome taxis these are about
# n^-2, n^-2.8 and n^-3.6.
SENS_DELTA = (1e-5, 1e-7, 1e-9)
# Clipping bound C: the primary C = 5 plus the 0.25 / 0.5 / 0.75 quantiles of the
# per-taxi-cell contribution distribution on PUBLIC SF data (bias-variance trade-off of
# contribution bounding: Amin et al. 2019; quantile-targeted clipping: Andrew et al. 2021).
SENS_C_PRIMARY = 5
SENS_C_QUANTILES = (0.25, 0.5, 0.75)
# Hotspot capacity k: 2.5%, 5%, 10% of the 400 public grid cells (a factor-of-2 span on
# each side of the primary in log scale; the analyst's capacity is a task parameter, so
# results are reported as a function of it rather than at one value).
SENS_K = (10, 20, 40)

# Noise trials per cell. Monte Carlo standard error scales as 1/sqrt(trials); every reported
# metric carries a bootstrap interval over trials, so the Monte Carlo error of each result is
# measured and visible rather than assumed.
TRIALS = 30

# The release covers every public grid cell, so the primary evaluation covers all 400
# cells (an analyst can wrongly certify an empty cell); occupied cells are a secondary
# analysis. Empty source cells also enter the analyst's calibration, because the analyst
# sees empty-cell releases.
EVAL_FULL_GRID = True
