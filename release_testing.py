"""Seeded and overridable releases, for simulation and tests ONLY.

Reproducible noise and a fixed released query (`Y_override`) are what tests need to check
the information flow, and they must never be used to publish data. The operational interface
(release_interface.py) exposes neither and does not import this module.
"""
from __future__ import annotations

from typing import Mapping, Optional, Tuple

import numpy as np
import pandas as pd

import release_interface as RI


def release_cell_seeded(cell_data: pd.DataFrame, policy: RI.TaskPolicy, mechanism: str,
                        rng_query: np.random.Generator, rng_meta: np.random.Generator,
                        Y_override: Optional[float] = None) -> dict:
    return RI._release_cell_core(cell_data, policy, mechanism, rng_query, rng_meta, Y_override)


def release_grid_seeded(target_cells: Mapping[Tuple[int, int], pd.DataFrame], grid_size: int,
                        policy: RI.TaskPolicy, mechanism: str, seed: int) -> list:
    out = []
    for x in range(grid_size):
        for y in range(grid_size):
            rq = np.random.default_rng(np.random.SeedSequence([seed, x, y, 1]))
            rm = np.random.default_rng(np.random.SeedSequence([seed, x, y, 2]))
            rec = release_cell_seeded(target_cells.get((x, y), RI.EMPTY_CELL), policy, mechanism, rq, rm)
            rec.update({"cell_x": x, "cell_y": y})
            out.append(rec)
    return out
