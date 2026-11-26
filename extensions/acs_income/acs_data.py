"""ACS PUMS data for the occupation-income workload (no dependency on the core pipeline).

Loads person records through Folktables, applies the ACSIncome population filter, reads the
public list of occupation codes and their major groups from the PUMS data dictionary, and
computes the public clipping bound from the source state. Settings come from prereg_acs.py.
A synthetic generator with the same schema is provided for tests only.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from . import prereg_acs as RA


# ---------------------------------------------------------------------------------------
# Loading (Folktables)
# ---------------------------------------------------------------------------------------
def _source(root: str):
    from folktables import ACSDataSource
    return ACSDataSource(survey_year=RA.ACS_SURVEY_YEAR, horizon=RA.ACS_HORIZON,
                         survey=RA.ACS_SURVEY, root_dir=root)


def load_persons(state: str, root: str, download: bool = False) -> pd.DataFrame:
    """Raw PUMS person records of one state (Folktables)."""
    return _source(root).get_data(states=[state], download=download)


def load_definitions(root: str, download: bool = False) -> pd.DataFrame:
    """The public PUMS data dictionary for the survey year (Folktables).

    Folktables' dictionary download writes into <root>/<year>/<horizon>/ without creating
    that directory (its person-data download does create it), and saves the server's
    response without checking it. So the directory is created first, and the loaded
    dictionary is validated: it must list the occupation codes."""
    import os
    base = os.path.join(root, str(RA.ACS_SURVEY_YEAR), RA.ACS_HORIZON)
    os.makedirs(base, exist_ok=True)
    defs = _source(root).get_definitions(download=download)
    n_occ = int(((defs[0] == "VAL") & (defs[1] == RA.ACS_GROUP_VAR)).sum()) if defs.shape[1] >= 2 else 0
    if n_occ == 0:
        bad = os.path.join(base, "definition.csv")
        if os.path.exists(bad):
            os.remove(bad)                    # so the next run downloads it again
        raise RuntimeError(f"the PUMS data dictionary at {bad} has no {RA.ACS_GROUP_VAR} value rows; "
                           "the download probably failed (removed it). Check the network and rerun.")
    return defs


# ---------------------------------------------------------------------------------------
# Population and public groups
# ---------------------------------------------------------------------------------------
def apply_population_filter(df: pd.DataFrame) -> pd.DataFrame:
    """The ACSIncome filter (folktables.adult_filter), applied unchanged."""
    f = RA.ACS_FILTER
    keep = ((df["AGEP"] > f["AGEP_gt"]) & (df["PINCP"] > f["PINCP_gt"]) &
            (df["WKHP"] > f["WKHP_gt"]) & (df["PWGTP"] >= f["PWGTP_ge"]))
    out = df.loc[keep, [RA.ACS_GROUP_VAR, RA.ACS_CONTRIBUTION_VAR]].copy()
    out = out[pd.to_numeric(out[RA.ACS_GROUP_VAR], errors="coerce").notna()]
    out[RA.ACS_GROUP_VAR] = pd.to_numeric(out[RA.ACS_GROUP_VAR]).astype(int)
    out[RA.ACS_CONTRIBUTION_VAR] = out[RA.ACS_CONTRIBUTION_VAR].astype(float)
    return out.reset_index(drop=True)


def _major_group(label: str) -> str:
    """Major group = the label prefix before the first hyphen (e.g. 'MGR-Chief Executives'
    -> 'MGR'). A label without a prefix is its own group."""
    label = str(label).strip()
    head = label.split("-", 1)[0].strip()
    return head if ("-" in label and head.isalpha() and head.isupper()) else label


def public_groups(definitions: pd.DataFrame) -> pd.DataFrame:
    """Every non-missing OCCP code in the public data dictionary, with its label and major
    group. Codes with no workers in a state are kept: the released set is fixed in advance."""
    d = definitions[(definitions[0] == "VAL") & (definitions[1] == RA.ACS_GROUP_VAR)]
    code = pd.to_numeric(d[4], errors="coerce")
    g = pd.DataFrame({"code": code, "label": d[6].astype(str)}).dropna(subset=["code"])
    g["code"] = g["code"].astype(int)
    g = g.drop_duplicates("code").sort_values("code").reset_index(drop=True)
    g["major_group"] = g["label"].map(_major_group)
    return g


# ---------------------------------------------------------------------------------------
# Public clipping bound (from the source state only)
# ---------------------------------------------------------------------------------------
def clipping_bound(source_persons: pd.DataFrame, quantile: float) -> float:
    """C = the given quantile of the source state's contributions (public data)."""
    return float(np.quantile(source_persons[RA.ACS_CONTRIBUTION_VAR].to_numpy(), quantile))


def contributions_by_group(persons: pd.DataFrame, groups: pd.DataFrame) -> Dict[int, np.ndarray]:
    """Contributions (one per person) of every public group; empty for unoccupied codes."""
    by = persons.groupby(RA.ACS_GROUP_VAR)[RA.ACS_CONTRIBUTION_VAR].apply(lambda s: s.to_numpy())
    return {int(c): (by[c] if c in by.index else np.zeros(0)) for c in groups["code"]}


# ---------------------------------------------------------------------------------------
# Synthetic data in the PUMS schema (tests only; never used for reported results)
# ---------------------------------------------------------------------------------------
_SYNTH_PREFIXES = ("MGR", "BUS", "FIN", "CMM", "ENG", "SCI", "EDU", "MED", "SAL", "OFF",
                   "CON", "PRD", "TRN", "EAT", "CLN")


def synthetic_definitions(n_codes: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [["VAL", RA.ACS_GROUP_VAR, "C", 4, "bbbb", "bbbb", "N/A (less than 16 years old)"]]
    for i in range(n_codes):
        pre = _SYNTH_PREFIXES[i % len(_SYNTH_PREFIXES)]
        rows.append(["VAL", RA.ACS_GROUP_VAR, "C", 4, f"{10 * (i + 1):04d}", f"{10 * (i + 1):04d}",
                     f"{pre}-Synthetic Occupation {i}"])
    rows.append(["VAL", RA.ACS_GROUP_VAR, "C", 4, "9920", "9920", "Unemployed, With No Work Experience"])
    _ = rng  # deterministic; seed kept for interface symmetry
    return pd.DataFrame(rows)


def synthetic_persons(definitions: pd.DataFrame, n_persons: int, income_scale: float,
                      seed: int, empty_share: float = 0.05) -> pd.DataFrame:
    """Persons with lognormal incomes whose location varies by occupation and major group, so
    that occupations within a major group are dependent (tests the cluster logic)."""
    rng = np.random.default_rng(seed)
    g = public_groups(definitions)
    g = g[g["code"] != 9920]
    occupied = g.sample(frac=1.0 - empty_share, random_state=seed)
    mg_effect = {m: rng.normal(0, 0.4) for m in occupied["major_group"].unique()}
    occ_effect = occupied["major_group"].map(mg_effect).to_numpy() + rng.normal(0, 0.2, len(occupied))
    size = rng.dirichlet(np.full(len(occupied), 0.7))
    occ = rng.choice(occupied["code"].to_numpy(), size=n_persons, p=size)
    loc = dict(zip(occupied["code"], occ_effect))
    inc = np.exp(np.log(income_scale) + np.array([loc[c] for c in occ]) + rng.normal(0, 0.8, n_persons))
    df = pd.DataFrame({"AGEP": rng.integers(17, 80, n_persons), "PINCP": np.round(inc) + 101,
                       "WKHP": rng.integers(1, 60, n_persons), "PWGTP": rng.integers(1, 200, n_persons),
                       "OCCP": occ.astype(float)})
    # a few records the ACSIncome filter must remove
    bad = rng.choice(n_persons, size=max(1, n_persons // 50), replace=False)
    df.loc[bad[: len(bad) // 2], "WKHP"] = 0
    df.loc[bad[len(bad) // 2:], "AGEP"] = 15
    return df
