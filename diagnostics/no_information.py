"""No-information baseline for the support and clipping decisions (diagnostic only).

What it is: the decision an analyst makes with no release at all. Under the decision loss
(c_FP * false certifications + c_FN * false rejections) / groups, the Bayes action given no
information is the same for every group: certify all of them exactly when the prior
probability of the event is at least c_FP / (c_FP + c_FN) (the cost-sensitive Bayes cutoff;
Elkan, IJCAI 2001). The prior probability is the event's prevalence on the public source, so
the baseline uses no target information.

Why: it shows how much information the query itself carries about each decision. If the
query-only analyst scores close to this baseline, the query is nearly uninformative about the
decision, and a metadata gain repairs an uninformed decision rather than improving a good one.

No fitted classifier is added: with no release, the prior is the same for every group, so the
Bayes action is constant, and a separately trained classifier would be a new modelling choice.
The module reads only the records' contributions; it does not touch the core pipeline.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np


def truths(cells: Sequence[dict], C: float, n: float, tau: float) -> Dict[str, np.ndarray]:
    """True event indicators per group: support N >= n, clipping K > tau * N."""
    N = np.array([float(c["N"]) for c in cells])
    K = np.array([float((np.asarray(c["cd"]["pings"], float) > C).sum()) for c in cells])
    return {"support": N >= n, "clipping": K > tau * N}


def _scores(certify_all: bool, truth: np.ndarray, c_fp: float, c_fn: float) -> dict:
    p = float(truth.mean())
    if certify_all:   # every group certified: no false rejections
        return {"prevalence": p, "decision": "certify all", "precision": p, "recall": 1.0,
                "fpr": 1.0, "loss": c_fp * (1.0 - p)}
    return {"prevalence": p, "decision": "certify none", "precision": np.nan, "recall": 0.0,
            "fpr": 0.0, "loss": c_fn * p}


def no_information_rows(source: Sequence[dict], targets: Dict[str, Sequence[dict]], C: float,
                        n_source: float, n_targets: Dict[str, float], tau_values: Iterable[float],
                        primary_tau: float, cost_ratios: Iterable[float]) -> List[dict]:
    """One row per (evaluated setting, task, cost ratio [, tau]). The constant decision is fixed
    on the source; it is then scored on the source itself (in-domain) and on each target."""
    rows = []
    for r in cost_ratios:
        c_fp, c_fn = float(r), 1.0          # the core's convention: cost_ratio = c_FP / c_FN
        cutoff = c_fp / (c_fp + c_fn)
        for task, taus in (("support", [primary_tau]), ("clipping", list(tau_values))):
            for tau in taus:
                src_truth = truths(source, C, n_source, tau)[task]
                prior = float(src_truth.mean())
                certify_all = prior >= cutoff
                for name, cells, n in (("source (in-domain)", source, n_source),
                                       *[(k, v, n_targets[k]) for k, v in targets.items()]):
                    row = {"evaluated_on": name, "task": task, "cost_ratio_FP_to_FN": c_fp,
                           "tau": tau if task == "clipping" else np.nan, "cutoff": cutoff,
                           "source_prevalence": prior}
                    row.update(_scores(certify_all, truths(cells, C, n, tau)[task], c_fp, c_fn))
                    rows.append(row)
    return rows
