# Writing features

A **feature** is a new field built from existing fields, such as an earnings yield or a delivery spike.
Once validated, it can be used by name in any alpha expression and in other features, exactly like `close`.

This guide is the contract for anyone adding features, human or LLM. The validator enforces it, so a
feature that breaks a rule is rejected rather than trusted. Read it fully before writing a spec.

## Contents

1. [Quick start](#quick-start)
2. [The spec](#the-spec)
3. [Names and categories](#names-and-categories)
4. [Units](#units)
5. [Missing values](#missing-values)
6. [Point in time: no future data](#point-in-time-no-future-data)
7. [Per-stock, not cross-sectional](#per-stock-not-cross-sectional)
8. [Python features](#python-features)
9. [Worked examples](#worked-examples)
10. [What the validator checks](#what-the-validator-checks)
11. [Before you finish](#before-you-finish)

## Quick start

1. See which fields exist: `alphasim data info` (add `--dataset <id>` for another dataset), and which
   features exist: `alphasim feature list`. Operators are listed in the app's editor autocomplete and in
   `backend/alphasim/operators/`.
2. Write `features/<category>/<id>.yaml`:

   ```yaml
   id: fund_earnings_yield_a
   version: 1
   category: fundamental
   description: Latest annual net profit over market capitalisation
   unit: ratio
   expr: net_profit_a / cap
   author: llm
   ```

3. Validate it, from `backend/`: `.venv\Scripts\alphasim feature validate fund_earnings_yield_a -v`
4. Fix every `fail` and read every `warn`. The feature is usable once it passes.

The UI's Features page writes the same spec for you, with `author: ui`.

## The spec

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | Unique name; see [Names](#names-and-categories). Must match the file name. |
| `version` | yes | Start at 1. Increase it when you change what the feature means. |
| `category` | yes | One of the categories below. The file must be in `features/<category>/`. |
| `description` | yes | One sentence a researcher can act on: what it measures, and over what window. |
| `unit` | yes | `price`, `shares`, `currency`, `currency_per_share`, `ratio`, `percent` or `number`. |
| `expr` | one of | An expression, written as in the Simulate editor. Multi-line with `name = ...;` is fine. |
| `python` | one of | A `.py` file name in the same folder, defining `compute(ctx)`. Use only when an expression can't do it. |
| `inputs` | python only | Every field the Python code reads. `ctx.field()` refuses anything else. |
| `lookback` | no | Sessions of history needed before the first value (informational). |
| `author` | yes | `llm`, `human` or `ui`. |
| `datasets` | no | Restrict to these dataset ids. Leave out if it works on any dataset with the inputs. |
| `notes` | no | Caveats a user should know, e.g. "only about 200 companies have fundamentals". |

Prefer `expr`. Every operator is already tested for look-ahead and NaN handling, so an expression
feature inherits that safety; Python code doesn't.

## Names and categories

`<prefix>_<concept>[_<window or variant>]`, lowercase snake_case, at most 48 characters.

| Category | Prefix | For | Example |
|---|---|---|---|
| `price` | `px_` | Transformations of prices and returns | `px_gap_mean_5` |
| `volume` | `vol_` | Volume, traded value, delivery, liquidity | `vol_delivery_spike_60` |
| `technical` | `tech_` | Indicators combining price and volume over time | `tech_amihud_20` |
| `fundamental` | `fund_` | Accounting data, alone or against price | `fund_book_to_price_a` |
| `event` | `evt_` | Timing around results, corporate actions, bans | `evt_results_fresh_q` |
| `macro` | `macro_` | Market-wide series (the same for every stock) | `macro_vix_zscore_250` |
| `other` | `misc_` | Anything else | `misc_fo_eligible` |

- Put the window in sessions at the end: `_20`, `_250`. Use `_a` and `_q` for annual and quarterly inputs.
- Don't reuse a field, operator or existing feature name. To change a feature's meaning, either increase
  `version` or create a new id.

## Units

Units let the editor warn when someone adds a price to a volume. Declare the unit the result
really has. The validator infers the unit from the expression, and fails if they disagree.

- Dividing two values of the same unit gives `ratio`: `net_profit_a / cap`, `close / vwap`.
- `price × shares` gives `currency`.
- A ratio, percent or number leaves the other unit unchanged: `close * 2` is a price.
- Ranks, z-scores, correlations, counts and comparisons give `number`.
- `percent` means 0–100, as in `delivery_pct`. `ratio` means a fraction, where 0.05 = 5%.

If the validator says the unit "can't be inferred", it trusts your declaration: double-check it.

## Missing values

- **Missing is NaN, never 0.** A stock with no data must not look like a stock with a zero value.
- **No infinities.** Division by zero in an expression already gives NaN. Python code must return NaN too.
- **Fill forward only on purpose, with a limit**: `ts_backfill(x, 60)` carries the last value for at
  most 60 sessions. Never fill indefinitely: stale values look like fresh ones.
- Expect NaN on halted days, before listing, after delisting, and before a fundamental's first publication.

## Point in time: no future data

On each date a feature may use only information known at that date's close. This is the most
important rule. Breaking it makes every backtest that uses the feature worthless.

- **Never look forward.** No negative delays, no `t + 1` indexing, no `np.roll(x, -1)`.
- **No whole-history statistics.** Don't divide by a mean or standard deviation taken over all dates,
  don't rank a value against its whole history, and don't fit anything to the full sample. Use rolling
  windows: `ts_zscore(x, 250)`, not `(x - mean_over_all_time) / std_over_all_time`.
- **Fundamentals are already point-in-time:** a value appears from its publication date. Don't shift them earlier.
- **Never use target columns.** Forward returns and targets in a source file aren't fields, and must not be recreated.
- **Adjusted price levels are adjusted using later corporate actions.** Ratios and changes over time are
  safe (`close / ts_delay(close, 20)`). Comparing raw levels across stocks isn't (`rank(close)`). Use
  `close_raw` for levels.

The validator recomputes the feature with all data after a cut-off date removed, at three cut-offs.
Any value that changes means the feature used future data, and it's rejected.

## Per-stock, not cross-sectional

Features are computed over **every stock in the dataset**, not the alpha's universe. So
`rank(x)` inside a feature ranks against about 2,600 stocks, not the TOP200 an alpha trades.

- Build per-stock quantities in features: ratios, changes, rolling statistics.
- Leave `rank`, `zscore`, `group_neutralize` and similar to the alpha, which applies them within its universe.
- Cross-sectional operators are allowed but produce a warning. Use them only when the whole market
  is the right comparison, and say so in `notes`.

This also means a feature behaves like a raw field under the alpha's **Pasteurize** setting. With Pasteurize
on, `ts_mean(returns, 5)` written inline in an alpha averages only the days a stock was in the universe,
while a feature `px_ret_mean_5` averages every day. With Pasteurize off, the two are identical.

## Python features

Use Python only for logic an expression can't do, such as a streak count or a stateful filter.

```python
"""tech_up_streak: consecutive sessions with a positive return (0 after a down day)."""

import numpy as np


def compute(ctx):
    returns = ctx.field("returns")          # dates x instruments, read-only, float64
    out = np.full(ctx.shape, np.nan)
    streak = np.zeros(ctx.shape[1])
    for t in range(ctx.shape[0]):           # Walk forward: row t may use rows <= t only.
        r = returns[t]
        streak = np.where(np.isnan(r), streak, np.where(r > 0, streak + 1, 0.0))
        out[t] = np.where(np.isnan(r), np.nan, streak)
    return out
```

- `ctx.field(name)` returns a read-only dates × instruments float64 array, and only for names in `inputs`.
- `ctx.op("ts_mean", x, 20)` calls any operator that doesn't need the simulation context.
- `ctx.dates`, `ctx.instruments` and `ctx.shape` describe the panel.
- Return a float array of exactly `ctx.shape`.
- Be pure: no files, network, randomness, global state or printing. The same inputs must give the same output.
- Walk time forward, and never let row `t` read a row after `t`.

## Worked examples

All of these use fields from `nse_master`.

```yaml
# features/price/px_gap_mean_5.yaml: average overnight gap over a week
id: px_gap_mean_5
version: 1
category: price
description: Mean overnight return (previous close to today's open) over the last 5 sessions
unit: ratio
expr: ts_mean(ret_overnight, 5)
author: llm
```

```yaml
# features/volume/vol_delivery_spike_60.yaml: unusual delivery today
id: vol_delivery_spike_60
version: 1
category: volume
description: Today's delivery percentage as a z-score against its own last 60 sessions
unit: number
expr: ts_zscore(delivery_pct, 60)
author: llm
notes: Empty for BE/BZ series stocks, which have no delivery data.
```

```yaml
# features/fundamental/fund_book_to_price_a.yaml: a feature built on two fields
id: fund_book_to_price_a
version: 1
category: fundamental
description: Book value (share capital plus reserves) over market capitalisation, from the latest annual results
unit: ratio
expr: (share_capital_a + reserves_a) / cap
author: llm
notes: About 200 companies have fundamentals.
```

```yaml
# features/event/evt_results_fresh_q.yaml: 1 within 20 days of quarterly results
id: evt_results_fresh_q
version: 1
category: event
description: 1 if quarterly results were published in the last 20 calendar days, otherwise 0
unit: number
expr: if_else(days_since_results_q <= 20, 1, 0)
author: llm
```

A feature may use another feature by name once that one is valid, e.g. `ts_mean(px_gap_mean_5, 20)`.

## What the validator checks

| Check | Fails when |
|---|---|
| Schema and name | A required key is missing, the id breaks the naming rules, or the file is in the wrong folder |
| Dependencies | A name doesn't exist on the dataset, a feature it uses isn't valid, or dependencies form a cycle |
| Expression | The expression doesn't parse or type-check, or the result isn't a per-stock, per-date value |
| Unit | The declared unit differs from the inferred one (a warning when both are dimensionless) |
| Compute | The expression or Python code raises an error, or returns the wrong shape |
| Values | Any infinity, or every value is the same |
| Coverage | Every value is NaN (a warning below 5% of listed stock-days) |
| Look-ahead | Removing data after a cut-off changes any earlier value |
| Duplicate | Over the last 250 sessions, both values and day-to-day changes correlate above 0.999 with an existing field or feature |

Warnings don't block a feature, but you should be able to explain each one in `notes`.

A feature is checked per dataset, and exposed only while its definition, its dependencies and the data
build are the ones it was validated against. After any of them changes, run `alphasim feature validate` again.

## Before you finish

- [ ] The file is `features/<category>/<id>.yaml`, and the id has the category's prefix.
- [ ] The description says what it measures and over what window.
- [ ] The unit is what the result really is.
- [ ] Missing data gives NaN, never 0, and any fill-forward has a limit.
- [ ] Nothing reads future rows or whole-history statistics.
- [ ] No cross-sectional step, or a reason in `notes`.
- [ ] `alphasim feature validate <id> -v` passes, and every warning is explained.
- [ ] It isn't a copy of an existing field or feature.
