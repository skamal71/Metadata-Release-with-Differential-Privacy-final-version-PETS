"""GPS-trace preprocessing for the SF (public calibration) and Rome (target) taxi data.

Used by dp_metadata_pipeline.preprocess_data and load_sf_cells whenever
DP_CALIBRATION_SOURCE=gps (the default). All settings are PUBLIC and were fixed
before any inference result was inspected:

  unit    : a taxi's contribution to a cell = number of distinct SLOT_MIN-minute time
            slots in which it reports >= 1 GPS fix inside the cell (sampling-rate
            invariant as long as each source samples at least once per slot)
  window  : the first WINDOW_DAYS days of each dataset (contributions grow with time)
  area    : hard-coded public bounding boxes (no data-dependent quantile trimming)
  sources : Rome = CRAWDAD roma/taxi raw GPS (data/taxi_february.txt, "id;timestamp;POINT(a b)")
            SF   = CRAWDAD epfl/mobility raw Cabspotting GPS (directory of new_<cab>.txt,
                   lines "lat lon occupancy unix_time"); occupancy is ignored so both
                   cities count all GPS fixes.

Parsed pings are cached as .npz next to the source so repeated calls (many grid sizes,
many scripts) do not re-parse the raw files.

Run directly for the coverage / sampling report used to justify the slot length:
    python3 mobility_data.py data/taxi_february.txt data/cabspotting
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SLOT_MIN = float(os.environ.get("DP_SLOT_MIN", "5"))
WINDOW_DAYS = float(os.environ.get("DP_WINDOW_DAYS", "21"))
# Public, fixed window starts: local midnight on a Saturday in each city, expressed in the
# time base each parser uses. Rome timestamps are parsed as local wall-clock time, so its
# start is local midnight directly; SF timestamps are UTC epoch seconds, and SF midnight in
# May (Pacific daylight time, UTC-7) is 07:00 UTC. The window must NOT depend on the data:
# a data-derived start lets one contributor shift every other contributor's slots.
WINDOW_START = {
    "rome": os.environ.get("DP_WINDOW_START_ROME", "2014-02-01 00:00:00"),   # Sat, local
    "sf": os.environ.get("DP_WINDOW_START_SF", "2008-05-17 07:00:00"),       # Sat 00:00 PDT
}
PARSER_VERSION = "2"


def window_start_seconds(city: str) -> float:
    return float((pd.Timestamp(WINDOW_START[city]) - pd.Timestamp("1970-01-01")).total_seconds())
SF_RAW_DIR = os.environ.get("DP_SF_RAW_DIR", next((q for q in ("data/cabspotting", "data/cabspottingdata") if os.path.exists(q)), "data/cabspottingdata"))
ROME_RAW = os.environ.get("DP_ROME_PATH", next((q for q in ("data/taxi_february.txt", "data/tax.csv") if os.path.exists(q)), "data/taxi_february.txt"))

# Public boxes as (lat_min, lat_max, lon_min, lon_max). Rome: inside the GRA ring road;
# SF: the City and County of San Francisco (mainland). Override via env if needed:
# DP_BBOX_ROME="41.80,41.99,12.37,12.62"
BBOX = {
    "rome": (41.80, 41.99, 12.37, 12.62),
    "sf": (37.70, 37.82, -122.52, -122.35),
}
for _city in ("rome", "sf"):
    _v = os.environ.get(f"DP_BBOX_{_city.upper()}")
    if _v:
        BBOX[_city] = tuple(float(x) for x in _v.split(","))


def settings() -> dict:
    return {"slot_min": SLOT_MIN, "window_days": WINDOW_DAYS, "window_start": dict(WINDOW_START),
            "bbox_rome": BBOX["rome"], "bbox_sf": BBOX["sf"], "sf_raw_dir": SF_RAW_DIR,
            "parser_version": PARSER_VERSION}


# -----------------------------------------------------------------------------
# Parsing (cached)
# -----------------------------------------------------------------------------
def _source_id(src: str) -> str:
    """Identity of a raw source: resolved path, sizes and modification times (every cab file
    for a directory), and the parser version. Any change invalidates the cache."""
    import hashlib
    p = Path(src).resolve()
    h = hashlib.sha256(f"{PARSER_VERSION}|{p}".encode())
    files = sorted(p.glob("new_*.txt")) if p.is_dir() else [p]
    for f in files:
        st = f.stat()
        h.update(f"|{f.name}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _cache_path(src: str, city: str) -> Path:
    p = Path(src)
    base = p if p.is_dir() else p.parent
    return base / f".gps_pings_{city}_{_source_id(src)[:16]}.npz"


def _cache_valid(cache: Path, src: str) -> bool:
    if not cache.exists():
        return False
    try:
        with np.load(cache, allow_pickle=False) as z:
            return "source_id" in z.files and str(z["source_id"]) == _source_id(src)
    except Exception:
        return False


def _save(path: Path, taxi, t, lat, lon, names, source_id: str = ""):
    np.savez(path, taxi=taxi.astype(np.int32), t=t.astype(np.int64),
             lat=lat.astype(np.float64), lon=lon.astype(np.float64), names=np.asarray(names),
             source_id=np.asarray(source_id))


def _load(path: Path):
    z = np.load(path, allow_pickle=False)
    return z["taxi"], z["t"], z["lat"], z["lon"]


def _orient(a: np.ndarray, b: np.ndarray, city: str):
    """Return (lat, lon), detecting which column is latitude from the public box."""
    lat_lo, lat_hi, _, _ = BBOX[city]
    ma, mb = np.nanmedian(a), np.nanmedian(b)
    if lat_lo - 1 <= ma <= lat_hi + 1:
        return a, b
    if lat_lo - 1 <= mb <= lat_hi + 1:
        return b, a
    raise ValueError(f"cannot identify latitude column for {city}: medians {ma:.3f}, {mb:.3f}")


def rome_pings(filepath: str):
    cache = _cache_path(filepath, "rome")
    if _cache_valid(cache, filepath):
        return _load(cache)
    df = pd.read_csv(filepath, sep=";", names=["taxi_id", "timestamp", "point"], dtype=str)
    xy = df["point"].str.extract(r"POINT\(([-\d\.]+)\s+([-\d\.]+)\)").astype(float)
    lat, lon = _orient(xy[0].to_numpy(), xy[1].to_numpy(), "rome")
    # Rome timestamps carry a constant +01 offset in February; the first 19 characters
    # give local wall-clock time, which is all slotting needs (only differences matter).
    ts = pd.to_datetime(df["timestamp"].str.slice(0, 19), format="%Y-%m-%d %H:%M:%S", errors="coerce")
    t = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()
    codes, names = pd.factorize(df["taxi_id"].str.strip())
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(t)
    _save(cache, codes[ok], t[ok], lat[ok], lon[ok], names.astype(str), _source_id(filepath))
    return _load(cache)


def sf_pings(raw_dir: str = SF_RAW_DIR):
    raw_dir = raw_dir or SF_RAW_DIR
    d = Path(raw_dir)
    if not d.is_dir():
        raise FileNotFoundError(
            f"Raw Cabspotting directory not found: {d}. Download cabspottingdata.tar.gz from "
            "https://ieee-dataport.org/open-access/crawdad-epflmobility and extract it there, "
            "or set DP_SF_RAW_DIR.")
    cache = _cache_path(str(d), "sf")
    files = sorted(f for f in glob.glob(str(d / "new_*.txt")))
    if not files:
        raise FileNotFoundError(f"No new_<cab>.txt files in {d}")
    if _cache_valid(cache, str(d)):
        return _load(cache)
    taxi, t, lat, lon, names = [], [], [], [], []
    for k, f in enumerate(files):
        a = pd.read_csv(f, sep=r"\s+", header=None, names=["lat", "lon", "occ", "t"],
                        dtype=float, engine="c")
        taxi.append(np.full(len(a), k, dtype=np.int32))
        t.append(a["t"].to_numpy()); lat.append(a["lat"].to_numpy()); lon.append(a["lon"].to_numpy())
        names.append(Path(f).stem.replace("new_", ""))
    lat, lon = _orient(np.concatenate(lat), np.concatenate(lon), "sf")
    _save(cache, np.concatenate(taxi), np.concatenate(t), lat, lon, names, _source_id(str(d)))
    return _load(cache)


# -----------------------------------------------------------------------------
# Contributions
# -----------------------------------------------------------------------------
def cell_of(lat, lon, city: str, grid_size: int):
    """Public grid cell of each point (the box and grid are public constants)."""
    lat_lo, lat_hi, lon_lo, lon_hi = BBOX[city]
    cx = np.minimum(((np.asarray(lon) - lon_lo) / (lon_hi - lon_lo) * grid_size).astype(np.int64), grid_size - 1)
    cy = np.minimum(((np.asarray(lat) - lat_lo) / (lat_hi - lat_lo) * grid_size).astype(np.int64), grid_size - 1)
    return cx, cy


def contributions(taxi, t, lat, lon, city: str, grid_size: int) -> pd.DataFrame:
    """One row per (cell, taxi): pings = distinct SLOT_MIN-minute slots present."""
    lat_lo, lat_hi, lon_lo, lon_hi = BBOX[city]
    t0 = window_start_seconds(city)                            # public, fixed
    keep = ((t >= t0) & (t < t0 + WINDOW_DAYS * 86400.0)
            & (lat >= lat_lo) & (lat < lat_hi) & (lon >= lon_lo) & (lon < lon_hi))
    tx, tt, la, lo = taxi[keep], t[keep], lat[keep], lon[keep]
    cx, cy = cell_of(la, lo, city, grid_size)
    slot = ((tt - t0) // (SLOT_MIN * 60.0)).astype(np.int64)
    n_slots = int(np.ceil(WINDOW_DAYS * 86400.0 / (SLOT_MIN * 60.0)))   # public
    key = ((tx.astype(np.int64) * grid_size + cx) * grid_size + cy) * n_slots + slot
    uniq = np.unique(key)
    cell_taxi = uniq // n_slots
    ct_keys, counts = np.unique(cell_taxi, return_counts=True)
    cy_ = ct_keys % grid_size
    cx_ = (ct_keys // grid_size) % grid_size
    tx_ = ct_keys // (grid_size * grid_size)
    return pd.DataFrame({"cell_x": cx_.astype(int), "cell_y": cy_.astype(int),
                         "taxi_id": tx_.astype(int), "pings": counts.astype(int)})


def rome_counts(filepath: str, grid_size: int) -> pd.DataFrame:
    return contributions(*rome_pings(filepath), "rome", grid_size)


def sf_cell_frames(grid_size: int, raw_dir: str = SF_RAW_DIR) -> List[pd.DataFrame]:
    c = contributions(*sf_pings(raw_dir), "sf", grid_size)
    return [g[["pings"]].reset_index(drop=True) for _, g in c.groupby(["cell_x", "cell_y"])]


def sf_cell_coords(grid_size: int, raw_dir: str = SF_RAW_DIR) -> List[tuple]:
    """(cell_x, cell_y) of each SF cell, in exactly the order sf_cell_frames returns them."""
    c = contributions(*sf_pings(raw_dir), "sf", grid_size)
    return [(int(k[0]), int(k[1])) for k, _ in c.groupby(["cell_x", "cell_y"])]


SLOT_CANDIDATES = (1, 2, 5, 10, 15, 30)
ACTIVE_GAP_S = 30 * 60   # gaps longer than this are treated as off-shift, not sampling


def coverage_report(rome_path: str, sf_dir: str = SF_RAW_DIR) -> pd.DataFrame:
    """Per city: share of fixes inside the public box and window, and sampling completeness.

    For each candidate slot length s, `gaps_le_{s}min` is the share of consecutive
    within-taxi gaps (during active periods, gap < 30 min) that are <= s minutes: the
    probability that a taxi present for a full slot is observed in it. A slot length is
    comparable across cities only if this share is high for BOTH sources."""
    rows = []
    for city, (taxi, t, lat, lon) in [("rome", rome_pings(rome_path)), ("sf", sf_pings(sf_dir))]:
        lat_lo, lat_hi, lon_lo, lon_hi = BBOX[city]
        t0 = window_start_seconds(city)
        in_win = (t >= t0) & (t < t0 + WINDOW_DAYS * 86400.0)
        in_box = (lat >= lat_lo) & (lat < lat_hi) & (lon >= lon_lo) & (lon < lon_hi)
        span_days = (np.nanmax(t) - np.nanmin(t)) / 86400.0
        rows.append({"city": city, "fixes": len(t), "taxis": int(len(np.unique(taxi))),
                     "data_span_days": span_days, "share_in_window": in_win.mean(),
                     "share_in_box_given_window": in_box[in_win].mean(),
                     "median_sampling_interval_s": _median_interval(taxi, t),
                     "p90_active_gap_s": float(np.percentile(_active_gaps(taxi, t), 90)),
                     **{f"gaps_le_{s_}min": float((_active_gaps(taxi, t) <= s_ * 60).mean())
                        for s_ in SLOT_CANDIDATES}})
    return pd.DataFrame(rows)


def _gaps(taxi, t):
    o = np.lexsort((t, taxi))
    dt = np.diff(t[o])
    same = np.diff(taxi[o]) == 0
    return dt[same & (dt > 0)]


def _active_gaps(taxi, t):
    g = _gaps(taxi, t)
    return g[g < ACTIVE_GAP_S]


def _median_interval(taxi, t) -> float:
    dt = _gaps(taxi, t)
    return float(np.median(dt)) if dt.size else float("nan")


if __name__ == "__main__":
    import sys
    rome = sys.argv[1] if len(sys.argv) > 1 else ROME_RAW
    sf = sys.argv[2] if len(sys.argv) > 2 else SF_RAW_DIR
    pd.set_option("display.width", 250)
    print(settings())
    print(coverage_report(rome, sf).to_string(index=False))
