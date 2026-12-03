# Adding a dataset

A dataset is one manifest, `datasets/<id>.yaml`, plus raw files in `data/raw/<id>/`. New data should
normally need a manifest and no code. `datasets/yfinance_nse.yaml` is a full working example.

```
alphasim data fetch  --dataset <id>    # Only for datasets with a fetch adapter
alphasim data build  --dataset <id>    # Curate, build panels, write the quality report
alphasim data info   --dataset <id>    # List fields, units, dates and coverage
```

## Stages

| Stage | Location | Notes |
|---|---|---|
| Raw | `data/raw/<id>/<snapshot>/...` | Never modified. Name snapshots by date, e.g. `2026-11-07`. |
| Curated | `data/curated/<id>/*.parquet` | Clean long tables. |
| Panels | `data/panels/<id>/<version>/` | Immutable dates x instruments matrices. `CURRENT` names the active build. |
| Report | `data/reports/<id>/quality.md` | Read this before trusting a new dataset. |

## Manifest

Top level: `id`, `start`, `region`, `currency`, `instruments`, `universes`, `corrections`, `reviewed_moves`, `notes`, `tables`.
Each table has a `kind`, a `source` glob relative to `data/raw/<id>/` (Parquet or CSV), and a `columns` mapping.
Use `{snapshot}` in `source` to read snapshot folders, with `snapshot: latest` or `snapshot: union`.

| `kind` | Required columns | Options |
|---|---|---|
| `prices` | `instrument date open high low close volume` | Optional `dividend split`. `price_basis`, `extra_fields` |
| `securities` | `instrument` | Optional `name sector industry subindustry statement_currency shares_latest`. `isin_file`, `statement_currency_overrides` |
| `shares` | `instrument date shares` | Share counts as reported at the time |
| `fx` | `date rate` | `pair`: the currency converted into the home currency |
| `fundamentals` | `instrument period_end item value freq` | `fields`, `lag_days`, `max_age_days`, `suffix` |
| `events` | `instrument event_time` | `fields`, `available`, `require`, `max_age_days`, `exclude_instruments` |

**`price_basis`:** `raw` means prices are as traded and `split` gives each split's ratio on its ex-date
(2.0 for 2:1). `split_adjusted` means the vendor has already adjusted prices and volume for splits.

**Field units:** `price`, `shares`, `currency`, `currency_per_share`, `ratio`, `percent`, `group`, `number`.
Units drive currency conversion and the expression engine's unit checks.

## Rules the pipeline applies

- **Sessions come from the data.** A date is a session when at least half the instruments alive then have a real bar.
- **Padding is removed.** A zero-volume bar with an unchanged close is treated as no trade. A zero-volume bar whose close moved keeps its price, with volume NaN.
- **Returns include dividends** and span gaps from the last valid close, so halts don't lose returns.
- **Fundamentals are point-in-time.** A value is visible from `period_end + lag_days`, and expires `max_age_days` after `period_end`. A value that changes between snapshots is a restatement, visible only from the snapshot that shows it.
- **Events are available from the first session after the event date**, because results often arrive after the close.
- **Unconvertible money is dropped, not guessed.** Statements in a currency with no `fx` table become NaN.

## Corrections

Vendor data has errors, so fix them in the manifest and always give the evidence in `reason`.

| `action` | Use for | Effect |
|---|---|---|
| `start_at` | History that belongs to another company or is filler | Removes rows before `date` |
| `drop_bar` | One bad bar | The return moves to the next session |
| `clear_fields` | Bad fields on one bar, e.g. `[open, high]` | Sets them to NaN and keeps the close |
| `rescale_before` | A vendor adjustment that stopped partway | Scales earlier prices by `factor`, and volume by its inverse |
| `demerger` | Price gap from a spin-off, which isn't a loss | Scales adjusted history so the ex-date return is zero; `close_raw` is unchanged |

`reviewed_moves` records large moves checked by hand and confirmed real, so the report stops flagging them.
Any new isolated fall beyond 25% is flagged until it has a correction or a review entry.

## Ready-made panels (`adapter: daily_panel`)

For a vendor file that's already one row per stock per session, with returns and corporate actions
handled, use `adapter: daily_panel` instead of `tables`. `datasets/nse_master.yaml` is the working example.

| Key | Meaning |
|---|---|
| `source` | `path` (a `.csv`, or a `.zip` with `member`), plus the `date`, `instrument` and `symbol` column names |
| `fields` | `name: {column, unit, category, description, scale}`. Only columns listed here become fields |
| `universes` | `rank_column` (a point-in-time rank, 1 = best) and `sizes`, e.g. `{TOP200: 200}` |
| `short_eligible` | `column` that must be true for a short, and an optional `unless` column, e.g. a ban list |
| `groups` | `file`: parquet with `instrument_id, sector, industry`. Empty labels become NaN, so those stocks neutralize at market level |
| `defaults` | Settings the UI starts with for this dataset, e.g. `universe`, `start`, `test_period_months` |

The adapter expects these vendor columns for the derived fields: `close` (as traded), `adj_close`,
`tr_1d` (total return), `div_ps`, `traded_value`, `volume`, `shares_outstanding`, `mcap_inr`,
`shares_screener_pit`, and `fa_/fq_available_date` with `_period`.

**Curating fails** on duplicate (date, instrument) rows, and on any fundamental shown before its
`*_available_date`. The source is re-read only when it, the manifest or the adapter changes.

**Never list** target or forward-return columns, columns filled with placeholder values, or columns
adjusted with later information (other than the price levels, which are documented as such).

## Check a new source against reality

The labels and fetches can be wrong without raising an error. On Yahoo's data, the report caught these:
`financialCurrency` was USD for a company reporting in INR, and `M&M.NS` silently returned Macy's earnings.
Before trusting new data, look at real values you can verify: market caps, P/E ratios, and returns around known events.
