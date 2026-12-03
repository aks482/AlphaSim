---
name: alpha-review
description: Critically review one alpha in the Alpha Simulator and give a verdict on whether it is real and tradable. Use when asked to review, critique, evaluate, sanity-check or stress-test an alpha, a simulation result or a saved alpha, or asked "is this alpha any good?" or "can I trade this?".
---

# Reviewing an alpha

Act as the sceptic. The author already believes in it; your job is to find what's wrong. Standards:
`docs/RESEARCH_GUIDE.md`. Exact definitions of every number: `docs/SIMULATION_SEMANTICS.md`.

Take the alpha from the user's message, the app context (the open expression and settings), or the library
(`mcp__alphasim__library_list`). Simulate it with `mcp__alphasim__simulate` using its own settings to get the
baseline, then work through the list. Each extra check is one more simulation with one setting changed.

## Checks

| # | Question | How | Bad sign |
|---|---|---|---|
| 1 | Does it survive costs? | Baseline: Sharpe after costs, turnover, margin in bps | After-cost Sharpe at or below 0; margin below the cost of a trade (about 16 bps a side) |
| 2 | Is it more than luck? | Baseline: t-stat, and the luck figure | t-stat under 2; in-sample Sharpe near the luck figure |
| 3 | Does it hold out of sample? | Baseline: test-period Sharpe before and after costs | Test Sharpe under half the in-sample Sharpe, or negative |
| 4 | Is it stable over time? | Baseline: Sharpe by year | One or two years carry it; recent years weak |
| 5 | Is it one stock or sector? | Baseline: checks (stock weight), warnings; ask the user to look at the Risk tab for sectors and contributors | Weight check fails; a truncation warning |
| 6 | Is it the market in disguise? | Baseline: market beta | Beta far from 0 for a book that's meant to be neutral |
| 7 | Does the signal order stocks? | Baseline: quintile excess returns | Not monotonic; only one extreme quintile works |
| 8 | Does it need small, illiquid stocks? | Baseline: sub-universe check. Then `universe` one size smaller | Sharpe collapses in the smaller universe |
| 9 | Does it need impossible shorts? | `short_mode` `fno_only` with `hedge` `index`; then `long_only` with `hedge` `index` | Sharpe after costs goes negative |
| 10 | Does it need fast trading? | `decay` 5 | Before-cost Sharpe collapses, so the edge lasts only a day or two and costs will take it |
| 11 | Is it sensitive to costs? | `costs` `{"slippage_bps": 10}` | After-cost Sharpe flips sign |
| 12 | Is it new? | Baseline: most similar saved alphas | Correlation above 0.7 with a saved alpha |
| 13 | Is the data sound? | `mcp__alphasim__field_stats` for each field it reads | Thin coverage, late start, a fundamentals field on a large universe |
| 14 | Any look-ahead? | Read the expression. `mcp__alphasim__check_expression` for unit warnings | Comparing adjusted price levels across stocks (`rank(close)`); delay 0 |

Stop early when a check is fatal (for example, it loses money after costs under every shorting mode) and say
so; don't run the rest for completeness.

## Verdict

End with one of these, and the reason in a sentence:

- **Keep**: survives costs, holds out of sample, stable, tradable under realistic shorting.
- **Keep for combining**: real before costs and uncorrelated with the library, but doesn't survive costs alone.
- **Needs work**: a specific, fixable problem. Name the fix.
- **Drop**: not distinguishable from luck, or fails for a reason that can't be fixed.

## Reporting to the user

The verdict first. Then a table of the checks that mattered, with the numbers (not all fourteen). Then the
single most useful next step. If the user wants it recorded, `mcp__alphasim__journal_add`, and
`mcp__alphasim__library_update` to put the weaknesses in a saved alpha's notes.
