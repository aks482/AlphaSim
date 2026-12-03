---
name: data-check
description: Inspect data fields in the Alpha Simulator before relying on them in an alpha. Use when asked what data is available, which fields exist for a theme, whether a field can be trusted, why an alpha has few positions or a late start, or before using fundamentals, events, delivery, short-interest or macro fields.
---

# Checking data before using it

An alpha is only as good as the fields under it. Most surprising results here come from the data: a field
that covers 200 companies, starts in 2024, or isn't known when the simulation assumes it is.

## 1. Find the fields

`mcp__alphasim__list_fields` with a search word or a category (`price`, `volume`, `fundamental`, `event`,
`macro`, `group`, `technical`, `other`). `mcp__alphasim__data_overview` for the dataset's dates, universes
and caveats.

## 2. Look at each one

`mcp__alphasim__field_stats` for the field. Read:

| What | Why it matters |
|---|---|
| `coverage` | Share of all stock-days with a value. Stocks not yet listed count as missing, so about 0.72 is full coverage for price fields here |
| Coverage by year | Share of listed stocks covered each year. A field that jumps from 5% to 60% makes early and late results incomparable |
| `first_date` | The alpha can't hold anything before this, plus the longest lookback in the expression |
| `unit` | Mixing units (price + volume) is almost always a mistake; the checker warns |
| Summary percentiles | Outliers and scale. A ratio with a 99th percentile a thousand times its median needs `rank` or `winsorize` |

## 3. Known traps in `nse_master`

- **Fundamentals** (`*_a` annual, `*_q` quarterly) cover about 200 companies. On TOP500 most stocks have no
  value, so the alpha holds a fraction of the universe. Use TOP200, and check how many positions it holds.
- **Quarterly fields and `*_q_hist` vectors** start in 2024. Four full quarters exist only from 2025, which
  leaves almost no in-sample history. Results on them aren't evidence yet.
- **`cap` and `sharesout`** are missing for most stocks before 2024.
- **Sector and industry** are today's labels applied to the past, and unknown for delisted stocks.
- **`open`, `high`, `low`, `close`** are adjusted with later corporate actions. Returns and ratios through
  time are fine. Comparing price levels across stocks (`rank(close)`) leaks future splits: use `close_raw`.
- **Macro fields** have the same value for every stock on a day. Ranking them across stocks gives nothing;
  use them through time (`ts_zscore`) or as a condition (`trade_when`).
- **`delivery_pct`** is empty for some trading series; **`short_qty`** covers under 1% of stock-days.
- **History is 6.5 years**, 2020 to mid-2026, which includes one crash and one long rally.

The dataset's own notes (in `mcp__alphasim__data_overview`) are the current list; `docs/DATA_FORMAT.md`
explains how fields are built and when each value becomes known.

## 4. Check how the alpha sees it

After `mcp__alphasim__simulate`, look at `first_position`, the long and short counts, and the warnings. A
count far below half the universe means the field is thin. A first position years after the data starts
means a long lookback or a late field.

## Reporting to the user

For each field: what it is, coverage now and how it changed, first date, and whether it's safe for the use
they have in mind. Say plainly when a field can't support the idea, and suggest the universe or the
alternative field that can.
