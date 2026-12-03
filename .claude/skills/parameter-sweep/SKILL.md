---
name: parameter-sweep
description: Design, run and read a parameter sweep for an alpha in the Alpha Simulator. Use when asked to tune, optimize, sweep or iterate an alpha's parameters (lookback windows, thresholds, decay, universe, neutralization), to find the best parameters, or to check how sensitive a result is to its parameters.
---

# Sweeping an alpha's parameters

The point of a sweep is to learn whether the idea works across a region of parameters. It is not to find the
best row. Method: `docs/RESEARCH_GUIDE.md`.

## 1. Turn the expression into a template

Replace each number worth varying with a `{name}` placeholder:

`rank(ts_delay(close, {skip}) / ts_delay(close, {lookback}) - 1)`

Vary only what the hypothesis leaves open. Two or three parameters is usual. Each extra parameter multiplies
the number of tries and raises the luck bar.

## 2. Choose the values

Forms accepted for each parameter and each swept setting:

| Form | Use for |
|---|---|
| `3, 5, 10` | A few specific values, or names such as `close, vwap` |
| `5:25:5` | A short, evenly stepped range |
| `lin(20, 60, 5)` | A range by count rather than step |
| `log(5, 250, 6)` | Lookback windows: effects change with the ratio of windows, so space them by ratio |

- Lookbacks: `log` spacing, 4 to 6 values, covering a few days to a year where the idea allows.
- Keep the first sweep under about 100 simulations (roughly one second each). Widen or refine afterwards.
- Settings go in `grid`: `decay` (`0, 3, 5, 10`) when turnover is the problem; `neutralization`
  (`market, sector`); `universe` (`TOP200, TOP500`) to see whether it holds in smaller stocks.
- Don't sweep `delay`: delay 0 is optimistic and isn't a fair alternative.

## 3. Run it

`mcp__alphasim__sweep` with `templates`, `variables`, optionally `grid` and `settings`. It appears on the
app's Sweep page, where the user can see the charts and the two-parameter table.

## 4. Read the report

In this order:

1. **Overall**: the share of combinations that are positive before costs and after costs. If most of the
   region is positive, the idea has something. If only a few rows are, it's probably noise.
2. **By parameter**: for each one, how the median Sharpe moves across its values.
   - Smooth and monotonic or gently humped: a real dependence. Pick from the flat part.
   - One value high and its neighbours low: noise. Don't pick it.
   - Hardly moves: the parameter doesn't matter. Fix it at a conventional value and drop it from the template.
3. **After costs by parameter**: longer windows and more decay cut turnover. The best value after costs is
   often not the best before costs. Costs are what you'll pay, so weigh this more.
4. **Luck**: the Sharpe expected from luck for this many tries. Rows below it are unproven.
5. **Test column**: a check on the region you chose. Don't choose by it.

## 5. Choose and confirm

- Pick a value in the middle of the good region, favouring round, conventional numbers (20, 60, 120, 250).
- Run that one combination with `mcp__alphasim__simulate` and continue with the confirmation steps of the
  `alpha-research` skill.
- If the region is good on one edge of the range, extend the range that way and sweep again, once.

## Reporting to the user

Say what the region is, not what the best row is: "works for lookbacks from about 120 to 250 days, any skip;
after costs only from 155 up". Give one table of the median by the parameter that matters most. Say how many
combinations were tried and the luck figure.
