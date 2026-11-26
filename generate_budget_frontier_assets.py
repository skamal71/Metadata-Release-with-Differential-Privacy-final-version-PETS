"""Generate manuscript-ready assets from the query/metadata budget frontier.

Run after budget_frontier.py. Assets are produced for every mechanism whose results exist
(the paper uses the analytic Gaussian mechanism, (epsilon, delta)-DP).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

LABELS = {"gaussian": ("Gaussian/(epsilon,delta)-DP", "Gaussian/$(\\varepsilon,\\delta)$-DP", "G"),
          "laplace": ("Laplace/epsilon-DP", "Laplace/$\\varepsilon$-DP", "L")}


def _global(path: Path, mech: str) -> pd.DataFrame:
    df = pd.read_csv(path / f"budget_frontier_summary_{mech}.csv")
    return df[df.evaluation_stratum == "Global"].sort_values("query_budget").reset_index(drop=True)


def available(path: Path):
    return [m for m in ("gaussian", "laplace") if (path / f"budget_frontier_summary_{m}.csv").exists()]


def _fmt(x, digits=2):
    return f"{float(x):.{digits}f}"


def build(results_dir: str = "evaluation_results", out_dir: str = "paper_assets/budget_frontier"):
    r = Path(results_dir)
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    mechs = available(r)
    if not mechs:
        raise SystemExit(f"no budget_frontier_summary_<mechanism>.csv in {r}")
    data = {m: _global(r, m) for m in mechs}

    def line_plot(ycol, ylabel, fname, scale=1.0, nominal=None):
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for m, df in data.items():
            ax.plot(df.query_budget, scale * df[ycol], marker="o", label=LABELS[m][0])
        if nominal is not None:
            ax.axhline(nominal, linestyle="--", linewidth=1, label="Nominal 90%")
        ax.set_xlabel("Query budget (remaining budget allocated to metadata)")
        ax.set_ylabel(ylabel)
        ax.legend()
        fig.tight_layout()
        fig.savefig(o / fname)
        plt.close(fig)

    line_plot("joint_abs_error", "Global mean absolute error", "budget_frontier_mae.pdf")
    line_plot("joint_coverage90", "Empirical coverage (%)", "budget_frontier_coverage.pdf", 100.0, 90.0)

    # Normalized information gain vs inferential benefit (ceiling fraction keeps mechanisms
    # comparable despite different native variances).
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m, df in data.items():
        ax.plot(100 * df.ceiling_fraction, df.nlpd_improvement, marker="o", label=LABELS[m][0])
        for _, row in df.iterrows():
            if round(float(row.query_budget), 1) in {0.1, 0.5, 1.0, 1.4, 1.5}:
                ax.annotate(f"q={row.query_budget:.1f}", (100 * row.ceiling_fraction, row.nlpd_improvement),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_xlabel("Information gain (% of base posterior-variance ceiling)")
    ax.set_ylabel("NLPD improvement over base posterior")
    ax.legend()
    fig.tight_layout()
    fig.savefig(o / "information_vs_inferential_benefit.pdf")
    plt.close(fig)

    rows = []
    for m, df in data.items():
        for _, x in df.iterrows():
            rows.append(f"{LABELS[m][1]} & {_fmt(x.query_budget,1)} & {_fmt(x.metadata_budget,1)} & "
                        f"{_fmt(x.information_utility,2)} & {_fmt(x.joint_var,2)} & {_fmt(x.joint_sq_error,2)} & "
                        f"{_fmt(x.joint_abs_error,2)} & {_fmt(100*x.joint_coverage90,1)} & {_fmt(x.joint_nlpd,2)} \\\\")
    tex = (r"""\begin{table*}[t]
\centering
\caption{Systematic query/metadata budget sweep. For each query budget, the remaining $\varepsilon$ budget is re-optimized across metadata fields using the public full-covariance allocator. NLPD is negative log predictive density (lower is better).}
\label{tab:budget_frontier}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Mechanism & Query & Metadata & Info. utility & $\overline{V}_{\mathrm{post}}$ & MSE & MAE & Coverage (\%) & NLPD \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
    (o / "table_budget_frontier.tex").write_text(tex)

    def row_at(df, q):
        return df.loc[(df.query_budget - q).abs().idxmin()]

    macros = []
    for m, df in data.items():
        t = LABELS[m][2]
        half, full = row_at(df, 0.5), row_at(df, float(df.total_budget.iloc[0]))
        macros += [f"\\newcommand{{\\Sweep{t}JointCoverageAtHalf}}{{{100*half.joint_coverage90:.1f}\\%}}",
                   f"\\newcommand{{\\Sweep{t}JointMAEAtHalf}}{{{half.joint_abs_error:.2f}}}",
                   f"\\newcommand{{\\Sweep{t}AllQueryMAE}}{{{full.joint_abs_error:.2f}}}",
                   f"\\newcommand{{\\Sweep{t}AllQueryCoverage}}{{{100*full.joint_coverage90:.1f}\\%}}"]
    (o / "budget_frontier_numbers.tex").write_text("\n".join(macros) + "\n")

    lines = ["Budget-frontier evaluation summary", ""]
    for m, df in data.items():
        best_mae = df.loc[df.joint_abs_error.idxmin()]
        best_nlpd = df.loc[df.joint_nlpd.idxmin()]
        c = df.iloc[(df.joint_coverage90 - 0.90).abs().argsort()[:1]].iloc[0]
        lines += [LABELS[m][0],
                  f"  minimum MAE at query={best_mae.query_budget:.2f}, metadata={best_mae.metadata_budget:.2f}: {best_mae.joint_abs_error:.4f}",
                  f"  minimum NLPD at query={best_nlpd.query_budget:.2f}, metadata={best_nlpd.metadata_budget:.2f}: {best_nlpd.joint_nlpd:.4f}",
                  f"  coverage closest to 90% at query={c.query_budget:.2f}, metadata={c.metadata_budget:.2f}: {100*c.joint_coverage90:.2f}%",
                  ""]
    checks = []
    for m in mechs:
        af = pd.read_csv(r / f"budget_frontier_allocations_{m}.csv")
        fields = [c for c in ["tau_sens", "tau_count", "tau_group_count", "tau_row_contrib"] if c in af.columns]
        checks.append(f"{m}: max |sum(allocation)-metadata_budget|={(af[fields].sum(axis=1) - af.metadata_budget).abs().max():.3e}; "
                      f"minimum allocation={af[fields].min().min():.3e}")
    lines += ["Allocation integrity", *[f"  {x}" for x in checks], ""]
    (o / "budget_frontier_audit.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="evaluation_results")
    ap.add_argument("--out-dir", default="paper_assets/budget_frontier")
    args = ap.parse_args()
    build(args.results_dir, args.out_dir)
