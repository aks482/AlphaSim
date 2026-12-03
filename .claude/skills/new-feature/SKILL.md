---
name: new-feature
description: Add a new data feature (a derived field usable by name in alpha expressions) to the Alpha Simulator and validate it. Use when asked to create, add or build a feature, field, factor, indicator or ratio such as an earnings yield, a volatility measure or a streak count, or when an alpha keeps repeating a sub-expression that deserves a name.
---

# Adding a feature

A feature is a per-stock field built from existing fields. `docs/FEATURE_GUIDELINES.md` is the contract and
the validator enforces it. Read that guide before writing a spec; this is the order of work.

## 1. Check it's needed

- `mcp__alphasim__list_fields` with a search word: it may exist already, as a field or a feature.
- A feature is per stock and through time. Anything that compares stocks on a day (`rank`, `zscore`, group
  operators) belongs in the alpha expression, not in a feature.

## 2. Check the inputs

`mcp__alphasim__field_stats` for each input: unit, coverage, first date. The feature inherits the worst
coverage among its inputs.

## 3. Write the spec

| Key | Rule |
|---|---|
| `id` | `<prefix>_<concept>_<window>`, lower case. Prefix by category: price `px`, volume `vol`, technical `tech`, fundamental `fund`, event `evt`, macro `macro`, other `misc` |
| `category` | One of the seven above |
| `description` | What it measures and over what window, in a sentence |
| `unit` | `ratio`, `percent`, `number`, `price`, `currency`, `shares` or `currency_per_share`. Must match what the expression produces |
| `expr` | The expression. Missing stays NaN: never fill with 0 |
| `lookback` | Sessions of history needed before the first value (optional) |
| `notes` | Caveats a user should know (optional) |

## 4. Expression features (the normal case)

1. `mcp__alphasim__feature_check` with the spec. Read every check: naming, units, look-ahead, coverage,
   values, duplicates.
2. Fix what failed and check again. Don't weaken a check to pass it: a look-ahead failure means the
   expression uses future data.
3. `mcp__alphasim__feature_save` when everything passes. The feature is then usable by name.
4. Try it in an alpha with `mcp__alphasim__simulate`, to see it behaves as intended.

## 5. Python features (only when an expression can't do it)

For logic the operators can't express, such as a run-length count. These are files, so each edit and command
needs the user's approval; say what you're creating first.

1. Write `features/<category>/<id>.yaml` with `python: <id>.py` and `inputs: [...]` in place of `expr`.
2. Write `features/<category>/<id>.py` with a pure `compute(ctx)` that reads data only through
   `ctx.field(name)` and returns a dates × instruments array. Follow the template in the guide.
3. Run, from `backend/`: `alphasim feature validate <id> -v`
4. Fix every failure and run it again until it passes. Never leave a feature unvalidated.
5. `alphasim feature list` to confirm its state is valid.

## Reporting to the user

The feature's id, what it measures, its coverage and first date, and one line on how to use it in an
expression. Mention any caveat that went into `notes`.
