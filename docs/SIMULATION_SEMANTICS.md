# Simulation semantics

How a single alpha becomes positions, trades and PnL. Code: `backend/alphasim/sim/`.
Every rule here is covered by a test in `backend/tests/test_sim.py` or `backend/tests/test_library.py`.

## Pipeline, in order

| Step | Rule |
|---|---|
| 1. Evaluate | The expression gives a value per date and stock. With **Pasteurize on**, every numeric field is NaN outside the universe before any operator sees it, so ranks compare universe stocks only. Infinities become NaN. |
| 2. Delay | **Delay 1:** the value used on day t was computed from data through day t-1. **Delay 0:** from data through day t. |
| 3. Universe | Values outside the universe become NaN, whatever Pasteurize is set to. |
| 4. NaN handling | **On:** a missing value takes the stock's last value while it stays in the universe. **Off:** the stock isn't held that day. |
| 5. Decay | Decay n ≥ 2 averages the last n days with weights n, n-1, … 1. A stock with no value today stays out. |
| 6. Neutralize | **Groups** (market, sector, industry, subindustry): the mean is removed within each group daily. A stock with no peer in its group moves to the next broader level (subindustry → industry → sector → market), and a warning appears if that affects over 1% of stock-days. **Risk factors** (slow, fast, slow + fast, reversion & momentum, crowding, statistical): see [Risk-factor neutralization](#risk-factor-neutralization). |
| 7. Short mode | **Long only** keeps positive values. **F&O only** sets negative values to 0 for stocks without stock futures that day or in the F&O ban list, using the dataset's `short_eligible` mask; shorts in a banned name are closed, which is stricter than reality. Datasets without the mask (Yahoo) treat it as theoretical, and the result says so. |
| 8. Weights | Each day is scaled so the sum of absolute weights is 1, then no weight may exceed **Truncation**. Capped excess is redistributed within the same side, so long and short totals are unchanged. If too few stocks exist to deploy the book under the cap, the book is partly deployed and a warning appears. |

## Risk-factor neutralization

BRAIN's risk factors are proprietary, so these are this project's own, with the same purpose. Code: `backend/alphasim/sim/risk.py`.

Each day, the alpha is regressed across stocks on an intercept plus the model's factor exposures, and the residual is kept. So
the result is also market-neutral. Exposures are standardized within the universe each day (z-score, clipped at ±3), and a
missing exposure counts as 0, the average. **Exposures are lagged by the delay**, like the alpha: under delay 1, day t uses
exposures computed from data up to t−1.

| Model | Factors |
|---|---|
| Slow | size, beta, volatility, momentum |
| Fast | 5-day return, 20-day return, volume surprise |
| Slow + fast | All seven above |
| Reversion & momentum | 5-day return, 20-day return, momentum |
| Crowding | abnormal volume, 60-day return |
| Statistical | Loadings on the top 5 principal components of the previous 250 sessions' standardized returns, for universe stocks with at least 80% of returns present. Refitted on the first session of each month using only earlier data. Before 120 sessions of history, only the market is removed. |

| Factor | Definition |
|---|---|
| size | log of the 60-session average traded value. A size proxy, because market cap is missing for most stocks before 2024 in `nse_master` |
| beta | 250-session regression slope of a stock's returns on the universe's equal-weighted return |
| volatility | 60-session standard deviation of returns |
| momentum | return from 250 to 20 sessions ago |
| 5-day, 20-day, 60-day return | close today over close n sessions ago, minus 1 |
| volume surprise | log of today's volume over its 20-session average |
| abnormal volume | log of the 5-session over the 60-session average volume |

## The book

On each session t, for each stock:

1. **Earn:** yesterday's closing position earns today's total return (close to close, dividends included). The position drifts with that return.
2. **Trade:** the drifted position is traded at today's close to `weight × booksize`.
   - A stock with no bar today (halt) can't trade, so it's held, and the gap return is earned when it trades again.
   - A stock past its last listed date is closed out.
   - **Max trade** caps each day's trade at that fraction of 20-day average traded value.
3. **Costs:** each trade pays the buy or sell rate in basis points: brokerage, STT, exchange charge, SEBI fee, GST on brokerage, exchange and SEBI, stamp duty on buys, plus assumed slippage. Defaults are today's statutory delivery rates, a zero-brokerage broker and 5 bps of slippage, applied flat across history. Every rate is a setting, shown under "Costs per trade" with the round-trip total.

4. **Hedge** (off by default): with **Hedge = index futures**, the book also holds minus its net stock exposure in the
   dataset's benchmark index (`benchmark` in the manifest; NIFTY 50 for `nse_master`), so a long-only or F&O-only book is
   dollar-neutral. Each day the hedge earns yesterday's hedge position times the index return, then trades at the close to
   minus that day's closing net exposure. Every hedge trade pays **Hedge cost** (default 4 bps a side, an assumption), and on
   the first session of each month the whole position pays it twice, for rolling to the next contract. The hedge trades the
   index level itself: the futures basis, lot sizes and margin aren't modelled. Dollar-neutral isn't beta-neutral, so a
   book of high-beta stocks keeps some market exposure, and the result's market beta shows how much.

So under delay 1, data up to close t-1 decides a trade at close t, which earns the return from close t to close t+1. Delay 0 assumes you can act on a day's closing data at that same close, which is optimistic, and the result says so.

## Metrics

Constant book, no compounding. **Capital** is the larger side of the book, averaged over days with positions: half the
gross book when long and short are equal (as BRAIN reports returns), and all of it when the book is long only. A hedged
long-only book still counts the whole book, because the stocks must be bought in full; futures margin isn't added.

| Metric | Definition |
|---|---|
| Sharpe | mean(daily PnL) / std(daily PnL) × √252 |
| Returns | annualized PnL / capital |
| Turnover | mean daily traded value / gross book |
| Fitness | Sharpe × √(\|Returns\| / max(Turnover, 12.5%)) |
| Drawdown | largest fall from peak cumulative PnL / capital |
| Margin | total PnL / total traded value, in basis points |
| t-stat | mean(daily PnL) / its standard error, which equals Sharpe × √years. Below about 2, the result is hard to tell from luck |

PnL includes the hedge's PnL. Costs include the hedge's costs. Turnover, margin and the ledger cover stock trades only.

Statistics start the day after the alpha first holds a position, so an alpha whose data starts late isn't diluted by empty years. The **test period** is the final N months. Checks use the in-sample period only, before costs.

## Checks

| Check | Rule | Source |
|---|---|---|
| Sharpe, Fitness, Turnover, Stock weight | Editable limits; defaults > 1.25, ≥ 1.0, 1–70%, ≤ 10% | Reported BRAIN thresholds for US delay-1 alphas, from secondary sources |
| Sub-universe Sharpe | The same alpha values on the next-smaller universe must reach factor × √(size ratio) × this Sharpe | Own rule; no public number |
| IS ladder Sharpe | Worst Sharpe over the last 2, 3, 4 and 5 in-sample years | Own rule |
| History length | In-sample years with positions | Own rule |
| Units | Expression mixes incompatible units | Own rule |
| Sharpe after costs | In-sample Sharpe after costs must be above 0 (editable). A warning, never a failure: an alpha that loses to costs alone can still help a portfolio, where trades net against other alphas | Own rule |
| Self-correlation | Daily PnL before costs is correlated with every saved alpha on the same dataset, over the days both were active (at least 60). Fails if any correlation is 0.7 or more (editable), unless this alpha's in-sample Sharpe is at least 10% above that alpha's. Not run when the library has no other alpha on the dataset. Saved alphas not yet simulated on the current data are skipped | Community-reported BRAIN rule, unconfirmed |

## The alpha library

Code: `backend/alphasim/alphas/library.py`. A saved alpha is one JSON file in `alphas/`: its expression, settings, labels
and the metrics from its last simulation. Its id is a hash of the expression and settings, so saving the same alpha again
updates the one entry. Its daily PnL is cached under `data/library/` and belongs to one panel build; after a data rebuild
the alpha is marked stale until it's simulated again.

**Compare** gives the pairwise correlation of daily PnL before costs, and what the selected alphas earn held together: the
average of each alpha's daily return on its own capital, over the days all of them were active. Each alpha pays its own
costs there, with no netting of opposite trades, so the after-cost figure is a lower bound on a real combined book.

## Parameter sweeps

Code: `backend/alphasim/alphas/batch.py`. Each expression template is crossed with every value of its `{placeholders}` and
every combination of the settings listed to sweep; duplicates are dropped, and the limit is 2,000 simulations. Each row is
exactly the single-alpha simulation with those settings. Rows aren't written to the run store.

Values for a parameter or setting, mixed freely and separated by commas:

| Form | Gives |
|---|---|
| `3, 5, close` | Those values |
| `5:50:5` | From 5 to 50 in steps of 5. Stops at the last step that fits |
| `lin(5, 50, 10)` | 10 values evenly spaced from 5 to 50 |
| `log(5, 250, 6)` | 6 values from 5 to 250, each a constant multiple of the last. Both ends must be above 0 |

A range whose ends (and step) are whole numbers gives whole numbers, rounded, because most parameters are lookback
windows: `lin(5, 50, 5)` is 5, 16, 28, 39, 50. Write an end as `5.0` to keep fractions. Ends closer together than the
number of values, such as `lin(0, 1, 5)`, always keep fractions.

**The report.** For each parameter or setting with more than one value, and each of its values, the report gives the
median Sharpe before costs, after costs and in the test period, and the median turnover, over every finished run that
used that value, whatever the others were. Parameters are ordered by how far they move the median Sharpe. The
two-parameter table shows the same median for each pair of values. A broad region of similar results is better evidence
than one value that stands far above its neighbours.

A batch reports **the Sharpe to expect from luck**: with N alphas that have no edge, each Sharpe estimate is roughly
normal with standard error √(252 / days), and the expected best of N is
`error × ((1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N·e)))`, with γ ≈ 0.5772 (Bailey and López de Prado's deflated Sharpe
ratio). Alphas in one batch are usually similar, not independent, so this bar is somewhat too high. Rank on in-sample
figures and use the test-period column as the check, since it wasn't used to choose.

## Things that differ from a production system

- Trades fill exactly at the close, with no market impact beyond the flat slippage assumption.
- Share counts in the ledger are notional, not whole shares. The portfolio backtest (M6) rounds to whole shares.
- Shorting is assumed possible in theoretical mode, which Indian cash equities don't generally allow overnight.
- F&O-only mode sizes shorts as if they were stock positions. Really they'd be stock futures, with lot sizes, margin, a
  monthly roll and different charges, none of which are modelled.
