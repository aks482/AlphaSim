---
name: combine-alphas
description: Choose a set of saved alphas that work well together in the Alpha Simulator and report what the combination earns. Use when asked to combine, blend or diversify alphas, build a portfolio or book of alphas, pick the best set from the library, or check how correlated saved alphas are.
---

# Combining saved alphas

Alphas are worth more together when their daily PnL isn't correlated. The simulator can currently compare
saved alphas and report an equal-capital combination; a full portfolio backtest with netting of trades isn't
built yet, so be clear about what the numbers do and don't include. Method: `docs/RESEARCH_GUIDE.md`.

## 1. See what's there

`mcp__alphasim__library_list`. Note each alpha's family (its tags), Sharpe before and after costs, test
Sharpe and turnover. Alphas marked stale were simulated on older data: tell the user, and ask them to press
"Simulate again" on the Alphas page before relying on those.

Only alphas on the same dataset can be compared.

## 2. Shortlist

- Drop alphas that fail on their own merits: negative before costs, or no out-of-sample support.
- Keep alphas that lose to costs alone only if they're clearly different from the rest; note them as such.
- Aim for one or two per family rather than several variants of one idea.

## 3. Compare

`mcp__alphasim__library_compare` with the shortlisted ids. Read the correlation matrix:

| Correlation | Meaning |
|---|---|
| Above 0.7 | The same idea. Keep the one with the better after-cost Sharpe, drop the other |
| 0.3 to 0.7 | Related. Both can stay, but they diversify little |
| -0.3 to 0.3 | Independent. These are what make a combination better than its parts |
| Below -0.3 | Opposed. Combining them cancels trades as well as risk; check each is real alone |

## 4. Build the set

Start with the best alpha after costs. Add the alpha least correlated with what's already in the set, and
compare again. Keep it if the combined Sharpe rises; otherwise leave it out. Stop when additions stop
helping. A handful of independent alphas beats many similar ones.

## 5. Read the combined result honestly

`held_together_at_equal_capital` gives Sharpe and returns before and after costs for the set.

- **Before costs** is a fair figure for the combination.
- **After costs is a lower bound**: each alpha pays its own costs here. A real combined book nets opposite
  trades before paying costs, so the true figure is higher, by an amount this tool can't measure.
- Equal capital is the only weighting available. No optimisation is done.
- It covers only the days when every alpha in the set was active.

## Reporting to the user

The chosen set and why each member is in it; the correlation matrix as a small table; combined Sharpe before
and after costs with the lower-bound caveat; which alphas were dropped as duplicates. If a family is missing
from the library (for example, nothing fundamental), say so as the most useful thing to research next.
