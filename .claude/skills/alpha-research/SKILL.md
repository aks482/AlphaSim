---
name: alpha-research
description: Take an alpha idea from hypothesis to a saved, journaled result in the Alpha Simulator. Use when asked to find, create, explore or research an alpha or trading signal, to test an idea ("does X predict returns?"), or to look for alphas in a field or theme such as momentum, reversal, delivery, fundamentals or results announcements.
---

# Researching an alpha

Follow `docs/RESEARCH_GUIDE.md`. This is the procedure, in order. Don't skip the first two steps to get to a
simulation sooner.

## 1. Find what's already known

- Read the learnings in your instructions for anything on this theme.
- `mcp__alphasim__experiments_search` and `mcp__alphasim__journal_read` with the theme's key words (a field
  name, an operator, "momentum"). If the idea was tested before, start from that result and say so.
- `mcp__alphasim__library_list` for saved alphas in the same family.

## 2. Write the hypothesis

Tell the user, in one or two sentences, why the signal should predict returns and in which direction. If you
can't give a reason, say that plainly and treat anything you find as exploratory.

## 3. Check the data

For every field the idea needs, `mcp__alphasim__list_fields` or `mcp__alphasim__field_stats`: coverage, first
date, unit. Stop and tell the user if a field covers too few stocks or starts too late for the result to mean
anything (the `data-check` skill has the detail).

## 4. First simulation

- Write the simplest expression that expresses the hypothesis. `mcp__alphasim__list_operators` when you need
  an operator; `mcp__alphasim__check_expression` if you're unsure it parses.
- `mcp__alphasim__simulate` with default settings.
- Read the whole result: Sharpe before and after costs, turnover, the checks, Sharpe by year, quintile
  returns, market beta, warnings.
- If the sign is wrong but the effect is strong and the hypothesis allows the opposite reading, say so and
  flip it once. Don't flip to chase a number.

## 5. Decide whether to continue

Stop here, and journal it, if the in-sample Sharpe before costs is below about 0.5, or the quintile returns
show no ordering. Most ideas end at this step; that's normal.

## 6. Sweep the parameters

Use the `parameter-sweep` skill: `mcp__alphasim__sweep` over the lookbacks and, if turnover is the problem,
`decay`. Choose a value from a broad good region.

## 7. Confirm

With the chosen parameters, simulate once more and check, in this order:

1. After costs in-sample: positive, and by how much.
2. The luck figure the tool reports against your in-sample Sharpe.
3. The test period, now and only now.
4. Stability: Sharpe by year, the sub-universe check, one neighbouring universe.
5. Realistic shorting: `short_mode` `fno_only` (or `long_only`) with `hedge` `index`.
6. Similar saved alphas in the result; above 0.7 correlation it's the same idea.

## 8. Save or drop

- Good enough: `mcp__alphasim__library_save` with a descriptive name, family tags and notes giving the
  hypothesis and known weaknesses. `mcp__alphasim__open_in_simulator` so the user can look at it.
- Not good enough: don't save it.

## 9. Record

`mcp__alphasim__journal_add` either way: hypothesis, experiments (the expressions and sweeps), result with
numbers, conclusion. If this confirms or contradicts something in the learnings, or it's the second time a
pattern has held, revise them with `mcp__alphasim__learnings_update`.

## Reporting to the user

Lead with the verdict in one sentence. Then a small table: Sharpe before costs, after costs, test, turnover.
Then what you'd try next. Keep the reasoning for the journal.
