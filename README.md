# HLP parking research

Notebooks on the Hyperliquid HLP vault: the APR, who else is in the vault, and public facts on the top 20 depositors.

The numbers come from cached public API responses in `data/raw/`.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 scripts/pull_data.py
python3 scripts/pull_depositors.py
jupyter nbconvert --execute --inplace notebooks/01_apr.ipynb
jupyter nbconvert --execute --inplace notebooks/02_market_participants.ipynb
jupyter nbconvert --execute --inplace notebooks/03_attribution.ipynb
```

Re-running `scripts/pull_data.py` writes a new timestamped folder and points `data/raw/LATEST` at it. `scripts/pull_depositors.py` writes to `data/raw/depositors/<pull>/` and leaves the main pull untouched. Notebooks 02 and 03 read the depositor pull.

## Layout

- `analysis/hl_lib.py` — API calls, rate-limit backoff, pagination, cache readers
- `analysis/metrics.py` — portfolio history and the 30-day return
- `analysis/depositors.py` — follower list and vault deposit and withdrawal rows
- `scripts/pull_data.py` — the main cached pull
- `scripts/pull_depositors.py` — per-wallet ledgers for notebook 02
- `scripts/write_notebooks.py` — generates the notebooks; edit this file and re-run it
- `notebooks/01_apr.ipynb` — vault addresses, 30-day APR, APR after a $1m or $10m deposit
- `notebooks/02_market_participants.ipynb` — listed depositors, the top 20, holding period, one recent deposit, one large exit
- `notebooks/03_attribution.ipynb` — public labels and account class for the top 20 depositors
- `data/raw/<pull>/` — raw JSON, each file stamped with the UTC pull time
- `data/raw/depositors/<pull>/` — raw JSON for the depositor pull

## Limits the notebooks print

- The API `apr` field is reported as returned. Its formula is not in the official docs. Notebook 01 uses the 30-day APR rebuilt from `pnlHistory`.
- Earn reserve endpoints return the current rate only.
- `vaultDetails` returned 100 followers, one of them the `Leader` row. The official docs do not state that cap. Shares in notebook 02 cover the listed depositors only.
- `daysFollowing` counts from `vaultEntryTime`.
- Notebook 03 adds a name only when a cached public source returns one. The class thresholds are printed in that notebook.
