"""Published population sizes F for the support threshold.

The support threshold is n = ceil(s * F), where F must be public and fixed independently of
the protected records, as Rome's published fleet is for the mobility workload. A count taken
from the target's own records is not: under add/remove adjacency it changes when one person
is added or removed. F is therefore each state's published 2018 ACS 1-year "Unweighted Sample
Count of the Population" (U.S. Census Bureau, table B00001), an external, fixed reference
value. B00001 was published through the 2018 data products and discontinued from 2019 on.

  python -m extensions.acs_income.public_reference --fetch     # Census Data API -> JSON file
  python -m extensions.acs_income.public_reference --show
  CENSUS_API_KEY=<key> python -m extensions.acs_income.public_reference --fetch   # if a key is required

If the API is unavailable, the two values can be copied from table B00001 (2018, ACS 1-year)
on data.census.gov into the JSON file by hand, in the same format.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict

from . import prereg_acs as RA

FIPS = {"CA": "06", "TX": "48"}
API = "https://api.census.gov/data/{year}/acs/acs1?get=NAME,{var}&for=state:{fips}"

# E, A, B
def _url() -> str:
    states = [RA.ACS_SOURCE_STATE, RA.ACS_TARGET_STATE]
    return API.format(year=RA.ACS_POPULATION_SIZE["year"], var=RA.ACS_POPULATION_SIZE["variable"],
                      fips=",".join(FIPS[s] for s in states))


def fetch(path: Path = Path(RA.ACS_POPULATION_SIZE["path"])) -> Dict[str, int]:
    """Query the Census Data API once and save the published values with their provenance."""
    url = _url()
    key = os.environ.get("CENSUS_API_KEY", "").strip()       # optional; free from api.census.gov
    query = url + (f"&key={key}" if key else "")
    try:
        with urllib.request.urlopen(query, timeout=60) as r:
            text = r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        raise RuntimeError(f"Census API returned HTTP {e.code}: {text[:400]!r}\n"
                           "If it asks for a key, get a free one at https://api.census.gov/data/key_signup.html "
                           "and rerun with CENSUS_API_KEY=<key>; or enter the values by hand (see --help).") from None
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        raise RuntimeError(f"Census API reply is not data. Its first characters were: {text[:400]!r}\n"
                           "If it asks for a key, get a free one at https://api.census.gov/data/key_signup.html "
                           "and rerun with CENSUS_API_KEY=<key>; or enter the values by hand (see --help).") from None
    header, body = rows[0], rows[1:]
    var = RA.ACS_POPULATION_SIZE["variable"]
    by_fips = {row[header.index("state")]: int(row[header.index(var)]) for row in body}
    values = {s: by_fips[FIPS[s]] for s in (RA.ACS_SOURCE_STATE, RA.ACS_TARGET_STATE)}
    rec = {"table": RA.ACS_POPULATION_SIZE["table"], "variable": var,
           "year": RA.ACS_POPULATION_SIZE["year"], "survey": "acs1", "values": values,
           "names": {s: body[[r[header.index("state")] for r in body].index(FIPS[s])][header.index("NAME")]
                     for s in values},
           "source_url": url, "retrieved_utc": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2))
    return values


def load(path: Path = Path(RA.ACS_POPULATION_SIZE["path"])) -> Dict[str, int]:
    """The published values, validated; raises if the file is missing or malformed."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. F must be the published B00001 value, not a count of the records: "
            "run  python -m extensions.acs_income.public_reference --fetch  first.")
    rec = json.loads(path.read_text())
    for key, want in (("table", RA.ACS_POPULATION_SIZE["table"]), ("year", RA.ACS_POPULATION_SIZE["year"])):
        if rec.get(key) != want:
            raise ValueError(f"{path}: {key} is {rec.get(key)!r}, expected {want!r}")
    vals = {s: rec["values"].get(s) for s in (RA.ACS_SOURCE_STATE, RA.ACS_TARGET_STATE)}
    for s, v in vals.items():
        if not isinstance(v, int) or v <= 0:
            raise ValueError(f"{path}: published value for {s} must be a positive integer, got {v!r}")
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fetch", action="store_true")
    g.add_argument("--show", action="store_true")
    a = ap.parse_args()
    vals = fetch() if a.fetch else load()
    print(json.dumps(vals, indent=2))


if __name__ == "__main__":
    main()
