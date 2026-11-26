"""Acceptance curve of the gate (appendix figure), from gate_reliability_sim.py's output.

  python diagnostics/plot_gate_reliability.py --dir evaluation_results/gate_reliability --out fig/gate_reliability.pdf

One panel per task. x: the true-gain levels of the pre-registered design, in order (quartiles of the
observed harmful gains, no gain, the threshold eta, quartiles of the observed beneficial gains; the
values themselves differ by configuration). y: the share of replicates in which the gate accepted,
on a scale that is linear up to 1% and logarithmic above, so the nominal 1.25% and the power near
100% are both readable. Color and marker = configuration; solid = additive shift (primary), dashed =
multiplicative shift (sensitivity). Hollow markers: more than half of the shifted losses are negative.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LEVELS = ["harmful q25", "harmful q50", "harmful q75", "no benefit", "threshold (eta)",
          "beneficial q25", "beneficial q50", "beneficial q75"]
TICKS = ["Q1", "Q2", "Q3", "0", r"$\eta$", "Q1", "Q2", "Q3"]
CONFIGS = [("mobility_block4", r"Taxi, $4\times4$ blocks", "#2a78d6", "o"),
           ("mobility_block2", r"Taxi, $2\times2$ blocks", "#eb6834", "s"),
           ("acs_single", "Census, single occupations", "#1baf7a", "^")]
TASKS = [("estimation", "Estimation"), ("support", "Contributor support"), ("clipping", "Clipping incidence")]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="evaluation_results/gate_reliability")
    ap.add_argument("--out", default="fig/gate_reliability.pdf")
    ap.add_argument("--setting", default="transferred", choices=["transferred", "in-domain"])
    a = ap.parse_args()
    oc = pd.read_csv(Path(a.dir) / "gate_reliability_oc.csv")
    oc = oc[oc.setting == a.setting]
    nominal = float(oc.nominal.iloc[0])

    plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "sans-serif"})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True)
    for ax, (task, title) in zip(axes, TASKS):
        ax.axhline(100 * nominal, color=MUTED, lw=0.8, ls=":", zorder=1)
        for cfg, label, color, marker in CONFIGS:
            for shift, ls in (("additive", "-"), ("multiplicative", "--")):
                d = oc[(oc.config == cfg) & (oc.task == task) & (oc["shift"] == shift)]
                d = d.assign(pos=d.true_gain_label.map({l: i for i, l in enumerate(LEVELS)})).dropna(subset=["pos"]).sort_values("pos")
                if d.empty:
                    continue
                ax.plot(d.pos, 100 * d.accept_rate, ls=ls, color=color, lw=1.2, zorder=2)
                for _, r in d.iterrows():
                    hollow = r.share_negative_shifted_losses > 0.5
                    ax.plot(r.pos, 100 * r.accept_rate, marker=marker, ms=4.2, color=color, zorder=3,
                            mfc="white" if hollow else color, mec=color, mew=1.0, ls="none")
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 1, 10, 100]); ax.set_yticklabels(["0", "1", "10", "100"])
        ax.set_xticks(range(len(LEVELS))); ax.set_xticklabels(TICKS, fontsize=7)
        ax.set_xlim(-0.4, len(LEVELS) - 0.6)
        ax.axvspan(3.5, 4.5, color=GRID, alpha=0.6, lw=0, zorder=0)       # the threshold column
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        for x, lab in ((1, "harmful"), (6, "beneficial")):
            ax.annotate(lab, xy=(x, 0), xycoords=("data", "axes fraction"), xytext=(0, -19),
                        textcoords="offset points", ha="center", va="top", fontsize=6.5, color=MUTED)

        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Accepted (%)")
    axes[0].text(-0.3, 100 * nominal * 1.08, "nominal 1.25%", fontsize=6, color=MUTED, va="bottom")
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.2, ms=4.2, label=l) for _, l, c, m in CONFIGS]
    handles += [plt.Line2D([], [], color=INK, lw=1.2, ls="-", label="additive shift (primary)"),
                plt.Line2D([], [], color=INK, lw=1.2, ls="--", label="multiplicative shift"),
                plt.Line2D([], [], color=INK, marker="o", mfc="white", ls="none", ms=4.2,
                           label="over half of shifted losses negative")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    fig.savefig(Path(a.out).with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
