"""Pre-registered settings for the second workload: occupation income from the U.S. Census
American Community Survey (ACS) Public Use Microdata Sample, via Folktables.

Fixed before any ACS result was computed. Every value states its basis (a citation, a
derivation, a rule carried over from the mobility workload, or an ablation); see
PREREG_ACS.md for the full justification. Settings not listed here are inherited
unchanged from prereg.py, so that the two workloads differ only in their data.
"""

# --- Data ------------------------------------------------------------------------------
# Folktables ACSIncome benchmark (Ding, Hardt, Miller & Schmidt, NeurIPS 2021): its
# default and primary survey year, the 1-year person survey.
ACS_SURVEY_YEAR = "2018"
ACS_HORIZON = "1-Year"
ACS_SURVEY = "person"

# Rule: the two largest state samples of the 1-year ACS (most occupations populated,
# largest samples). Source = public calibration; target = treated as protected.
ACS_SOURCE_STATE = "CA"
ACS_TARGET_STATE = "TX"

# Population: the ACSIncome filter (folktables.adult_filter), unchanged.
ACS_FILTER = {"AGEP_gt": 16, "PINCP_gt": 100, "WKHP_gt": 0, "PWGTP_ge": 1}

# Contribution r_a: the benchmark's income variable (total personal income, dollars).
ACS_CONTRIBUTION_VAR = "PINCP"
# Groups: occupation codes. The public group set is every non-missing OCCP code in the
# public PUMS data dictionary for ACS_SURVEY_YEAR, including codes with no workers in a
# state (released anyway, so the released set reveals nothing about occupancy).
ACS_GROUP_VAR = "OCCP"

# Records are unweighted (derivation): each person is in exactly one group, so adding or
# removing one person changes that group's T by at most C and its counts N and K by at
# most 1. Survey weights are unbounded, so weighted statistics would have unbounded
# sensitivity. The released statistics therefore describe the sample.
ACS_USE_WEIGHTS = False

# --- Clipping bound ------------------------------------------------------------------
# C = this quantile of the source state's contributions (public data), following
# quantile-based contribution bounding (Amin et al., ICML 2019; Andrew et al., NeurIPS
# 2021, whose default target quantile is the median). The other quantiles are the
# ablation, as in the mobility sensitivity grid (prereg.SENS_C_QUANTILES).
ACS_CLIP_QUANTILE_PRIMARY = 0.5
ACS_CLIP_QUANTILES_SECONDARY = (0.25, 0.75)

# --- Regimes ---------------------------------------------------------------------------
# Regime cutoffs: no ACS-specific setting. The core derives them from the public source by
# the Dalenius-Hodges rule (dp_metadata_pipeline.set_regime_cutoffs), here from California.

# --- Tasks -----------------------------------------------------------------------------
# Hotspots: k is the same share of the public groups as in mobility (20 of 400 cells),
# rounded to the nearest integer; the secondary values keep the 10/400 and 40/400 shares.
ACS_HOTSPOT_SHARE_PRIMARY = 20 / 400
ACS_HOTSPOT_SHARES_SECONDARY = (10 / 400, 40 / 400)
# Support: the mobility rule unchanged: share s = median of N / F over occupied source
# groups, n = ceil(s * F). F must be public and fixed independently of the protected records,
# as Rome's published fleet is: a count of the target's own records changes when one person is
# added or removed. F is each state's published 2018 ACS 1-year Unweighted Sample Count of the
# Population (U.S. Census Bureau, table B00001), fetched once by public_reference.py.
ACS_POPULATION_SIZE = {"table": "B00001", "variable": "B00001_001E", "year": 2018,
                       "path": "data/acs/public_reference_B00001_2018.json"}

# --- Spatial blocks are replaced by clusters -------------------------------------------
# Occupations have no spatial layout. Cluster = the occupation's major group, read from
# the prefix of its label in the public data dictionary (e.g. "MGR-", "FIN-"). Whole
# clusters are resampled when within-cluster dependence is present (cluster-robust
# inference: Cameron & Miller, J. Human Resources, 2015). Dependence is tested, as the
# analogue of the mobility Moran's I rule, by the intraclass correlation of the per-group
# paired loss differences within clusters (one-way random-effects ICC; Shrout & Fleiss,
# Psychological Bulletin, 1979) with a permutation test at the same level as Moran's I.
# If the ICC is not significant for any task, single occupations are the blocks.
ACS_DEPENDENCE_ALPHA = 0.05
ACS_DEPENDENCE_PERMUTATIONS = 999

# --- Baselines ---------------------------------------------------------------------------
# The private contribution histogram (integer contribution levels 1..C plus one bin above
# C) is defined for integer-valued contributions; income is continuous. Excluded, as
# confirmed by the authors (PREREG_ACS.md). A comparison baseline only, never a gate
# candidate, so no gate decision depends on it.
ACS_INCLUDE_HISTOGRAM_BASELINE = False
