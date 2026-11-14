# heatwave-run-scan-fmci

Code and derived results for the paper on exact run and scan distributions of heat-wave
indices under trending, seasonal, higher-order logistic Markov chains, computed with the
finite Markov chain imbedding (FMCI) method, with exact gradients, likelihood-based
inference, a Monte Carlo study and an out-of-sample test on GHCN-Daily station data.

Author: Md Samiul Alom. Licence: MIT (see `LICENSE`).

## Contents

| Path | What it is |
|---|---|
| `notebooks/j4lib.py` | Core library: logistic Markov model, design matrix, likelihood and exact gradients, FMCI run/scan distributions, profile-likelihood intervals |
| `notebooks/j4engine013.py` | Stage engine shared by notebooks 05a-07b (data loading, fitting, scoring) |
| `notebooks/j4extra013.py` | Extensions installed into the engine (Monte Carlo truth, intervals, smoke tests) |
| `notebooks/j4audit015.py` | Shard configuration and out-of-sample row normalisation |
| `notebooks/j4shards013.py` | Runs one stage shard: `run("<stage>")` |
| `notebooks/j4merge013.py` | Merges all shards into one set of result tables |
| `notebooks/j4summaries013.py` | Summary statistics from the merged results |
| `notebooks/results_figs023.py` | Paper tables and figures from the CSV outputs only (no refitting) |
| `notebooks/*_CPU.ipynb` | One notebook per pipeline stage (below) |
| `data/shard-configs/` | Shard settings (stage, shard index/count, replicates, time budget) |
| `outputs/` | Derived results under 5 MB, with `MANIFEST.md` (SHA-256 hashes) |
| `requirements.lock` | Pinned Python packages |

## Pipeline and run order

All notebooks run on a standard CPU runtime (Google Colab was used; any Linux machine with
Python 3.10+ works). Each notebook reads `PAPER_ROOT` (default `/content/j4-mcap`), writes to
`$PAPER_ROOT/outputs/`, and reads the outputs of earlier stages from
`$PAPER_ROOT/prior_outputs/`. Before each stage, copy everything produced so far
(`outputs/` of the earlier stages) into `prior_outputs/`.

| Order | Notebook | What it does |
|---|---|---|
| 1 | `01_theory_checks_CPU.ipynb` | Deterministic checks of the theory: FMCI pmfs against full enumeration, a published rectangular-chain example (Fu et al. 2002), gradient and Lipschitz checks |
| 2 | `02_download_CPU.ipynb` | Downloads the GHCN-Daily station files (US HCN, TMAX) from NOAA, records versions and hashes |
| 3 | `03_build_CPU.ipynb` | Builds daily exceedance series, ETCCDI-style percentile thresholds and the eligible station set |
| 4 | `05a_mc_main_CPU.ipynb` | Monte Carlo study, main scenarios |
| 5 | `05b_mc_intervals_CPU.ipynb` | Monte Carlo study, interval coverage |
| 6 | `05c_mc_selection_CPU.ipynb` | Monte Carlo study, model selection |
| 7 | `05d_mc_truth_CPU.ipynb` | High-precision Monte Carlo "truth" values for each scenario |
| 8 | `06_fit_oos_CPU.ipynb` | Fits on a training period and scores out-of-sample forecasts (coverage, PIT, RPS) |
| 9 | `07_application_CPU.ipynb` | Application to the station network (probabilities, return ratios) |
| 10 | `07b_sensitivity_CPU.ipynb` | Sensitivity analysis (SA6 files) |
| 11 | `08_merge_CPU.ipynb` | Merges all stage shards into result tables |
| 12 | `09_summaries_CPU.ipynb` | Summary tables |
| 13 | `10_results_tables_CPU.ipynb` | Paper tables and figures (`outputs/results023/`) |

Stages 05a-07b are split into shards (`data/shard-configs/`); run each shard of a stage
(set the shard file in `data/shard-configs/` that the notebook should use) and then merge.
The full Monte Carlo is long (several hours per shard on one CPU core); notebook 10 alone
reproduces every table and figure from the CSV files in `outputs/` in a few minutes:

```
pip install pandas matplotlib
python notebooks/results_figs023.py   # reads outputs/, writes figures/ and tables/
```

## How to reproduce

1. `pip install -r requirements.lock` (Python 3.10+; also `matplotlib` for notebook 10).
2. `export PAPER_ROOT=$(pwd)` and run the notebooks in the order above.
3. Compare your files with `outputs/MANIFEST.md`. Monte Carlo results are seeded and
   should match; downloaded data can differ if NOAA has updated GHCN-Daily since
   (the version used is in `outputs/ghcnd_version.txt`).

## Data

The analysis uses the public Global Historical Climatology Network - Daily (GHCN-Daily)
data from NOAA (US HCN stations, daily maximum temperature). Raw data are not included in
this repository. Notebook 02 downloads them from
<https://www.ncei.noaa.gov/pub/data/ghcn/daily/>. Dataset version 3.35 was used (accessed
2026-11-11); see `outputs/ghcnd_version.txt`.

Please cite the data as:

- Menne, M.J., I. Durre, R.S. Vose, B.E. Gleason, and T.G. Houston, 2012: An overview of the
  Global Historical Climatology Network-Daily Database. *Journal of Atmospheric and Oceanic
  Technology*, 29, 897-910. doi:10.1175/JTECH-D-11-00103.1
- Menne, M.J., I. Durre, B. Korzeniewski, S. McNeill, K. Thomas, X. Yin, S. Anthony, R. Ray,
  R.S. Vose, B.E. Gleason, and T.G. Houston, 2012: Global Historical Climatology Network -
  Daily (GHCN-Daily), Version 3.35. NOAA National Climatic Data Center.
  doi:10.7289/V5D21VHZ (accessed 2026-11-11).

Full citation notes: `outputs/ghcnd_citation.txt`.

## Files not included

Derived files of 5 MB or more (regenerated by the pipeline):

- `outputs/mc_results.csv` (148.1 MB)
- `outputs/oos_inventory.csv` (6.3 MB)
- `outputs/oos_rps_paired.csv` (11.4 MB)
- `outputs/oos_sets.csv` (8.9 MB)
- `outputs/sensitivity_SA6_oos_rps_paired.csv` (7.2 MB)
- `outputs/sensitivity_SA6_oos_sets.csv` (5.7 MB)

Text outputs are byte-for-byte copies, except that internal run labels in error
messages were renamed to match the code (`outputs/failures.csv`, `outputs/profile_target_status.csv`).

Also not included: raw GHCN-Daily files, parquet intermediates (`tmax*.parquet`,
`thresholds.parquet`) and per-shard result archives; all are rebuilt by notebooks 02-07b.

## Citation

If you use this code, please cite the paper (reference to be added on publication) and the
GHCN-Daily data above.
