---
name: research-report
description: Write up research done in the Alpha Simulator as a report for someone else to read, with evidence and caveats. Use when asked for a report, write-up, summary, memo or presentation of an alpha, a set of alphas or a research theme, especially one to show a company, a manager or an investor.
---

# Writing a research report

The reader wasn't in the chat and will judge the work by this document. They are likely to be a
practitioner: they'll look for costs, out-of-sample results and overfitting before anything else, and an
unsupported claim costs the whole report its credibility. Standards: `docs/RESEARCH_GUIDE.md`.

## 1. Gather the evidence

- The alphas: `mcp__alphasim__library_list`, and `mcp__alphasim__simulate` for current numbers on each.
- How they were found: `mcp__alphasim__journal_read` and `mcp__alphasim__experiments_search`, including how
  many variations were tried.
- How they relate: `mcp__alphasim__library_compare`.
- The method and its limits: `docs/SIMULATION_SEMANTICS.md` (timing, costs, capital, checks) and the data
  notes from `mcp__alphasim__data_overview`.

Use only numbers you obtained in this chat or that are in the journal. Don't quote a figure from memory.

## 2. Structure

1. **Summary**: what was found, in three or four sentences, with the headline after-cost figure and the
   main caveat. A reader who stops here should have the right impression.
2. **Idea**: the hypothesis for each alpha, in plain words, and the expression.
3. **Data and method**: dataset, dates, universe, delay, neutralization, costs assumed, in-sample and test
   periods. One short paragraph and a table.
4. **Results**: one table across alphas with Sharpe before costs, after costs, test Sharpe, t-stat, turnover,
   drawdown. Then Sharpe by year for the main alpha.
5. **Robustness**: parameter sweep (the region, not the best row), smaller universe, realistic shorting with
   the index hedge, higher slippage. Say how many variations were tried and the Sharpe expected from luck.
6. **Combination**: correlation between the alphas and the equal-capital result, with the lower-bound caveat
   on costs.
7. **Limits**: what this does not show. Always include: about 6.5 years of history; fills at the close with a
   flat slippage assumption and no market impact; theoretical shorting where it was used; today's sector
   labels; nothing has been traded live.
8. **Next steps**: what would raise confidence.

## 3. Writing it

- State results with their numbers and periods: "Sharpe 1.4 before costs and 0.7 after, in-sample 2020 to
  mid-2025" rather than "strong performance".
- Every before-cost figure has its after-cost figure beside it.
- Keep caveats next to the claims they qualify, stated once and plainly.
- Avoid "robust", "significant", "proven" unless the figure that justifies the word is in the sentence.
- Define terms a general finance reader might not know (fitness, decay, neutralization) on first use.
- No chat history: the reader doesn't care what was tried in what order, only what was found and how sure it is.

## 4. Where it goes

Ask the user where they want it if they haven't said. Writing a file (for example under `research/`) needs
their approval; say the path first. For a short summary, reply in the chat instead.

After writing, tell the user in two sentences what the report concludes and the weakest point in it, so they
aren't surprised by a question on it.
