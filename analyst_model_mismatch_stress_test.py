"""Controlled analyst-model mismatch stress test for the metadata-release framework.

This experiment is intentionally synthetic. It isolates the mechanism behind the
paper's empirical distinction between information gain and inferential benefit.
The true data-generating process is Gaussian, while the analyst uses the correct
base-query model but an increasingly biased intercept for the metadata link.
The assumed metadata coefficient and noise variance are held fixed, so the
analyst's posterior-variance reduction is constant across mismatch levels. This
lets us observe when a signal that remains equally informative in the analyst's
variance model stops improving, and then begins harming, predictive inference.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Z90 = 1.6448536269514722


def run(seed: int = 20260920, n: int = 500_000, out_dir: str = "evaluation_results",
        markers: dict[str, float] | None = None, max_mismatch: float = 3.0):
    """markers: optional {label: mismatch_sd} drawn as vertical lines on the figure
    (e.g., the realized SF->Rome group-count shift from analysis_experiments.py link-shift)."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    prior_var = 25.0
    query_noise_var = 25.0
    beta_true = 1.0
    residual_var = 4.0
    metadata_noise_var = 4.0
    metadata_cond_var = residual_var + metadata_noise_var
    metadata_cond_sd = np.sqrt(metadata_cond_var)

    T = rng.normal(0.0, np.sqrt(prior_var), n)
    Y = T + rng.normal(0.0, np.sqrt(query_noise_var), n)
    K = beta_true * T + rng.normal(0.0, metadata_cond_sd, n)

    # Exact base posterior under the true model.
    var_base = 1.0 / (1.0 / prior_var + 1.0 / query_noise_var)
    mean_base = var_base * (Y / query_noise_var)

    base_mae = float(np.mean(np.abs(mean_base - T)))
    base_cov = float(np.mean((T >= mean_base - Z90*np.sqrt(var_base)) &
                             (T <= mean_base + Z90*np.sqrt(var_base))))
    base_nlpd = float(np.mean(0.5 * (np.log(2*np.pi*var_base) + (T-mean_base)**2/var_base)))

    # Analyst assumes the correct slope and variance, but an intercept shifted by
    # lambda * SD(K|T). The posterior variance therefore stays fixed while the
    # posterior mean becomes increasingly misspecified.
    var_post = 1.0 / (1.0 / var_base + beta_true**2 / metadata_cond_var)
    info_utility = var_base - var_post

    records = []
    for lam in np.arange(0.0, max_mismatch + 1e-4, 0.25):
        assumed_intercept = float(lam * metadata_cond_sd)
        mean_post = var_post * (
            mean_base / var_base + beta_true * (K - assumed_intercept) / metadata_cond_var
        )
        mae = float(np.mean(np.abs(mean_post - T)))
        coverage = float(np.mean((T >= mean_post - Z90*np.sqrt(var_post)) &
                                 (T <= mean_post + Z90*np.sqrt(var_post))))
        nlpd = float(np.mean(0.5 * (np.log(2*np.pi*var_post) + (T-mean_post)**2/var_post)))
        # Misleading event (paper Eq. 39): variance reduced (always true here, since
        # var_post < var_base) AND realized absolute error increased.
        misleading = float(np.mean(np.abs(mean_post - T) > np.abs(mean_base - T)))
        records.append({
            "mismatch_sd": float(lam),
            "assumed_intercept_shift": assumed_intercept,
            "information_utility": float(info_utility),
            "base_mae": base_mae,
            "metadata_mae": mae,
            "mae_improvement": base_mae - mae,
            "base_coverage90": base_cov,
            "metadata_coverage90": coverage,
            "base_nlpd": base_nlpd,
            "metadata_nlpd": nlpd,
            "nlpd_improvement": base_nlpd - nlpd,
            "misleading_event_rate": misleading,
        })

    df = pd.DataFrame(records)
    df.to_csv(out / "analyst_model_mismatch_stress_test.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.plot(df["mismatch_sd"], df["mae_improvement"], marker="o", label="MAE improvement")
    ax.plot(df["mismatch_sd"], df["nlpd_improvement"], marker="s", label="NLPD improvement")
    ax.axhline(0.0, linestyle="--", linewidth=1)
    for label, x in (markers or {}).items():
        ax.axvline(float(x), color="gray", linestyle=":", linewidth=1.2)
        ax.annotate(label, (float(x), ax.get_ylim()[1]), fontsize=7, rotation=90,
                    va="top", ha="right", xytext=(-2, -2), textcoords="offset points")
    ax.set_xlabel("Metadata-model intercept mismatch (SD units)")
    ax.set_ylabel("Improvement over base posterior (positive is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "f9_model_mismatch_stress_test.pdf", bbox_inches="tight")
    plt.close(fig)

    with open(out / "analyst_model_mismatch_stress_test.txt", "w") as f:
        f.write("Controlled analyst-model mismatch stress test\n")
        f.write(f"base MAE={base_mae:.4f}, coverage90={100*base_cov:.2f}%, NLPD={base_nlpd:.4f}\n")
        f.write(f"assumed information utility is constant at {info_utility:.4f}\n")
        f.write(f"parameters: prior_var={prior_var}, query_noise_var={query_noise_var}, beta={beta_true}, "
                f"residual_var={residual_var}, metadata_noise_var={metadata_noise_var}, n={n}, seed={seed}; "
                f"SD unit = SD(K|T) = {metadata_cond_sd:.4f}\n")
        for lam in [0.0, 1.25, 1.5, 2.0]:
            r = df[np.isclose(df['mismatch_sd'], lam)].iloc[0]
            f.write(
                f"mismatch={lam:.2f} SD: MAE={r.metadata_mae:.4f}, "
                f"coverage90={100*r.metadata_coverage90:.2f}%, NLPD={r.metadata_nlpd:.4f}, "
                f"MAE improvement={r.mae_improvement:.4f}, NLPD improvement={r.nlpd_improvement:.4f}, "
                f"misleading={100*r.misleading_event_rate:.2f}%\n"
            )
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260920)
    ap.add_argument("--samples", type=int, default=500_000)
    ap.add_argument("--out-dir", default="evaluation_results")
    ap.add_argument("--max-mismatch", type=float, default=3.0)
    ap.add_argument("--marker", action="append", default=[],
                    help="label=value, e.g. 'SF->Rome Urban=1.8' (repeatable)")
    args = ap.parse_args()
    marks = {}
    for m in args.marker:
        k, v = m.rsplit("=", 1)
        marks[k] = float(v)
    out = run(args.seed, args.samples, args.out_dir, marks, args.max_mismatch)
    print(out.to_string(index=False))
