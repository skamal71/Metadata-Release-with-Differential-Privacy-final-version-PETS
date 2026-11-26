# ACS occupation-income workload (extension)

A second, non-geospatial workload for the gated metadata-release framework: occupation
income from the 2018 American Community Survey microdata, calibrated on California and
evaluated on Texas. **The core pipeline is not modified.** This directory loads the ACS
data and supplies the workload-specific pieces to the unchanged core at runtime; every
substitution and setting is listed, with its basis, in `PREREG_ACS.md`.

| File | Contents |
|---|---|
| `prereg_acs.py` | Pre-registered ACS settings |
| `PREREG_ACS.md` | The basis of every setting and substitution; open items |
| `acs_data.py` | Folktables loading, the public occupation groups, the clipping bound; synthetic test data |
| `acs_workload.py` | Configures and installs the workload into the core; the dependence test |
| `run.py` | Runs one step in a fresh process |
| `run_acs.sh` | Runs the full sequence |
| `public_reference.py` | Fetches and validates the published population sizes (table B00001) |
| `check_acs.py` | Fast checks of the ACS-specific logic (synthetic data) |

## Running

From the repository root (Python >= 3.9, the core requirements, and `pip install folktables`):

```bash
python extensions/acs_income/check_acs.py                       # fast checks, synthetic data
python -m extensions.acs_income.public_reference --fetch        # published population sizes (once)
bash extensions/acs_income/run_acs.sh --download                # real data (about 1 GB, CA and TX)
python diagnostics/paired_intervals.py evaluation_results/acs_income
```

The second command fetches each state's published 2018 ACS 1-year Unweighted Sample Count of
the Population (Census table B00001) into `data/acs/`; the run refuses to start without it, so
the support threshold never uses a count of the protected records.

`--download` lets Folktables fetch the 2018 1-year PUMS files into `data/acs`; later runs can
omit it. Results go to `evaluation_results/acs_income/` (the blocking sensitivity to a
`blocks_*` subdirectory), with `acs_manifest.json` recording the derived settings (C, regime
cutoffs, k, blocks, population sizes). Output labels are rewritten from the core's
"SF"/"Rome" to "CA"/"TX" by the final `relabel` step.

To test the whole sequence without downloading: `DP_METADATA_SMOKE=1 bash
extensions/acs_income/run_acs.sh --synthetic` (synthetic data, 2 trials; not results).
