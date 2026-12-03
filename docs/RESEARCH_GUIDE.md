# Research guide

How research is done in this simulator. The research assistant follows it in every chat, and it reads the
same for a person. It exists because the easy way to do alpha research, trying things until a number looks
good, produces alphas that don't work.

## The loop

1. **Start from what's known.** Read the learnings (they're in your instructions; `research/LEARNINGS.md`
   on disk). Before testing an idea, search the experiment log and the journal for it, so you build on
   earlier work instead of repeating it.
2. **State the hypothesis first.** One or two sentences: what behaviour of investors or companies would make
   this signal predict returns, and in which direction. An idea with no reason behind it is a search through
   noise.
3. **Check the data.** Look at each field's coverage and first date before relying on it. Fundamentals cover
   few companies and start late; a signal on a thin field is a bet on a handful of stocks.
4. **Simulate once, simply.** Default settings, no tuning. Read the whole result, not only the Sharpe.
5. **Sweep, don't hand-tune.** If the idea shows life, sweep its parameters and look for a broad region that
   works. A single best value surrounded by poor ones is noise.
6. **Decide on the evidence** (below), then save it, or drop it and say why.
7. **Write it down.** A journal entry for every idea, including the failures. Update the learnings when a
   pattern has held more than once.

## What counts as evidence

- **After costs, always.** Report Sharpe after costs next to Sharpe before costs. Costs here are about
  32 bps round trip, so an alpha turning over much more than 10% of its book a day has to be very good to
  survive. If it doesn't survive alone, say so; it may still be useful in a combination, but that has to be
  shown, not assumed.
- **The test period is for checking, never for choosing.** Choose parameters and settings on the in-sample
  period only. Look at the test period once the choice is made. If you change the alpha after seeing its
  test result, the test period is used up for that idea: say so in the journal.
- **Count the tries.** Every simulation and sweep row is logged. With N tries and no real edge, the best
  in-sample Sharpe is expected to be about the "luck" figure the tools report. A result near or below that
  figure is unproven, however good it looks.
- **Prefer t-stats to Sharpe on short history.** There are about 5.5 in-sample years. A Sharpe of 1 over
  that is a t-stat of about 2.3, which is weak evidence by itself.
- **Look for stability.** Sharpe by year, the sub-universe check, and a nearby universe. An alpha that works
  in one year or one universe is fragile.
- **Know what you're holding.** Market beta near zero for a neutral book; no single stock or sector carrying
  the result; quintile returns that rise steadily rather than one extreme quintile doing all the work.
- **Be realistic about shorting.** `theoretical` shorts can't be held in Indian cash equities. Before calling
  an alpha tradable, run it with `short_mode` `fno_only` or `long_only`, with `hedge` `index` so the result
  isn't just the market going up.
- **New, not a copy.** Check correlation with saved alphas before saving. A correlation above 0.7 with a
  saved alpha means it's the same idea; keep the better one.

## Saving and recording

- Save an alpha only when it clears the bar you'd defend to someone sceptical. Give it a name that says
  what it is, tags for its family (`momentum`, `reversal`, `volume`, `fundamental`, `event`), and notes with
  the hypothesis and its known weaknesses.
- A journal entry has a hypothesis, the experiments run, the result with numbers, and a conclusion that says
  what to do differently next time.
- `research/LEARNINGS.md` holds only what has held up: findings confirmed by more than one experiment,
  things that reliably don't work here, and quirks of this dataset. Keep it short, because it's read at the
  start of every chat. Remove an entry when later work disproves it.

## What not to do

- Don't report the best row of a sweep as the result. Report the region.
- Don't add parameters or conditions to rescue a failing idea; that fits noise. Go back to the hypothesis.
- Don't tune settings (decay, neutralization, truncation) on the test period, or keep re-running variants
  until the checks pass.
- Don't present a before-cost number without the after-cost number.
- Don't call something "robust", "significant" or "tradable" without the figures that show it.
