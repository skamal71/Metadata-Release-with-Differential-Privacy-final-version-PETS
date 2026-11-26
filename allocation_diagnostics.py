"""Full-covariance versus conditional-independence allocation diagnostics."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import dp_metadata_pipeline as P

OUTPUT_DIR = Path(os.environ.get("DP_RESULTS_DIR", "evaluation_results"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MECHANISM = P.MECHANISM
SEED = P.RANDOM_SEED


def residual_corr_stats(c, W, V):
    R = P.residual_covariance(c, W, V)
    d = np.sqrt(np.maximum(np.diag(R), 1e-15))
    corr = R / np.outer(d, d)
    mask = ~np.eye(len(d), dtype=bool)
    vals = np.abs(corr[mask])
    return float(vals.max()) if len(vals) else 0.0, float(vals.mean()) if len(vals) else 0.0


def main(sf_filepath=None):
    cal_cells = P.public_calibration_cells(sf_filepath)
    models = P.build_public_calibration_models(cal_cells, MECHANISM, P.QUERY_BUDGET, seed=SEED)
    deltas = np.array([P.SENSITIVITY[f] for f in P.PAID_FIELDS], dtype=float)
    rows = []
    for tier in P.TIERS:
        mdl = models['tiers'][tier]
        S = mdl.covariance
        V = float(S[0,0]); c = S[1:,0]; W = S[1:,1:]
        b_full = P.optimize_allocation_full_covariance(c, W, deltas, V, P.REMAIN_BUDGET, MECHANISM)
        b_ci = P.optimize_allocation_ci(c, W, V, deltas, P.REMAIN_BUDGET, MECHANISM)
        u_full = P.full_covariance_utility(b_full, c, W, deltas, MECHANISM, V)
        u_ci_eval = P.full_covariance_utility(b_ci, c, W, deltas, MECHANISM, V)
        mx, mean = residual_corr_stats(c, W, V)
        row = {
            'mechanism': MECHANISM,
            'tier': tier,
            'n_public_calibration_rows': mdl.n_rows,
            'V_cond': V,
            'U_fullcov_at_fullalloc': u_full,
            'U_fullcov_at_CIalloc': u_ci_eval,
            'residual_corr_abs_max': mx,
            'residual_corr_abs_mean': mean,
        }
        for i,f in enumerate(P.PAID_FIELDS):
            row[f'full_{f}'] = b_full[i]
            row[f'ci_{f}'] = b_ci[i]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / f'allocation_diagnostics_{MECHANISM}.csv', index=False)
    print(out.to_string(index=False))

if __name__ == '__main__':
    main()