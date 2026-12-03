"""Generated dataset with a known correct answer. Used by tests only, never shown in the UI.

Real data can't confirm the pipeline is right, because nobody knows its true values. Here
the true returns, PIT values and planted signal are known, so tests compare against them.
It goes through the same manifest, curate and panel code as real data, starting from raw
as-traded prices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

from alphasim.config import datasets_dir, raw_dir


@dataclass
class SyntheticTruth:
    dates: pd.DatetimeIndex
    instruments: list[str]
    returns: pd.DataFrame
    adjusted_close: pd.DataFrame
    signal: pd.DataFrame
    filler_date: pd.Timestamp
    split_events: dict[str, tuple[pd.Timestamp, float]] = field(default_factory=dict)
    delisted: str = "S005"
    late_listed: str = "S006"
    halted: str = "S007"
    halted_dates: pd.DatetimeIndex | None = None
    dividend_payer: str = "S008"
    usd_reporter: str = "S009"
    usd_inr: float = 80.0
    restated: str = "S000"
    restated_period: pd.Timestamp = pd.Timestamp("2018-12-31")
    restated_value: float = 0.0
    second_snapshot: str = "2021-06-15"


def write_synthetic_dataset(
    dataset: str = "synth",
    seed: int = 7,
    n_instruments: int = 40,
    n_sessions: int = 1500,
    signal_strength: float = 0.15,
) -> SyntheticTruth:
    """Write raw files and a manifest under ALPHASIM_HOME. signal_strength=0 gives a no-signal market."""
    rng = np.random.default_rng(seed)
    instruments = [f"S{i:03d}" for i in range(n_instruments)]
    all_days = pd.bdate_range("2015-01-05", periods=n_sessions + 1)
    filler_position = n_sessions // 2
    filler_date = all_days[filler_position]
    dates = all_days.delete(filler_position)

    T, N = len(dates), n_instruments
    sector = rng.integers(0, 4, N)
    market = rng.normal(0.0004, 0.009, T)
    sector_moves = rng.normal(0, 0.006, (T, 4))
    idio_vol = rng.uniform(0.01, 0.025, N)
    signal = rng.normal(0, 1, (T, N))
    returns = market[:, None] + sector_moves[:, sector] + rng.normal(0, 1, (T, N)) * idio_vol
    # The signal known at the close of t-1 moves the return of t.
    returns[1:] += signal_strength * idio_vol * signal[:-1]
    returns[0] = np.nan

    dividends = np.zeros((T, N))
    payer = instruments.index("S008")
    pay_days = np.arange(100, T, 250)
    dividends[pay_days, payer] = 2.0

    adjusted = np.zeros((T, N))
    adjusted[0] = rng.uniform(100, 1000, N)
    for t in range(1, T):
        adjusted[t] = adjusted[t - 1] * (1 + returns[t]) - dividends[t]

    volume_adjusted = rng.lognormal(13, 0.5, (T, N)) * (1 + np.arange(N) / 10)

    splits = {"S001": (dates[400], 2.0), "S002": (dates[900], 5.0)}
    truth = SyntheticTruth(
        dates=dates,
        instruments=instruments,
        returns=pd.DataFrame(returns, index=dates, columns=instruments),
        adjusted_close=pd.DataFrame(adjusted, index=dates, columns=instruments),
        signal=pd.DataFrame(signal, index=dates, columns=instruments),
        filler_date=filler_date,
        split_events=splits,
    )

    home = raw_dir(dataset)
    snap1, snap2 = home / "2021-01-15", home / truth.second_snapshot
    for folder in ("prices", "info", "shares", "statements", "earnings", "fx"):
        (snap1 / folder).mkdir(parents=True, exist_ok=True)
    (snap2 / "statements").mkdir(parents=True, exist_ok=True)

    halted_positions = np.arange(700, 705)
    truth.halted_dates = dates[halted_positions]
    # Prices don't move during the halt: the return after it covers the whole gap.
    halted = instruments.index("S007")
    adjusted[halted_positions, halted] = adjusted[halted_positions[0] - 1, halted]
    adjusted[halted_positions[-1] + 1 :, halted] = (
        adjusted[halted_positions[0] - 1, halted]
        * np.cumprod(1 + returns[halted_positions[-1] + 1 :, halted])
    )
    gap_return = adjusted[halted_positions[-1] + 1, halted] / adjusted[halted_positions[0] - 1, halted] - 1
    truth.returns.iloc[halted_positions, halted] = np.nan
    truth.returns.iloc[halted_positions[-1] + 1, halted] = gap_return
    truth.returns.iloc[halted_positions[-1] + 2 :, halted] = returns[halted_positions[-1] + 2 :, halted]
    truth.adjusted_close = pd.DataFrame(adjusted, index=dates, columns=instruments)

    statement_rows: list[dict] = []
    earnings_rows: list[dict] = []
    quarter_ends = pd.date_range("2015-03-31", dates[-1], freq="QE")
    year_ends = pd.date_range("2015-12-31", dates[-1], freq="YE")

    for j, name in enumerate(instruments):
        start, stop = 0, T
        if name == truth.delisted:
            stop = int(T * 0.6)
        if name == truth.late_listed:
            start = int(T * 0.3)

        after = np.ones(T)
        if name in splits:
            when, ratio = splits[name]
            after[dates < when] = ratio

        frame = pd.DataFrame(
            {
                "symbol": name,
                "date": dates,
                "Open": adjusted[:, j] * after * 0.999,
                "High": adjusted[:, j] * after * 1.01,
                "Low": adjusted[:, j] * after * 0.99,
                "Close": adjusted[:, j] * after,
                "Volume": volume_adjusted[:, j] / after,
                "Dividends": dividends[:, j] * after,
                "Stock Splits": [splits[name][1] if name in splits and d == splits[name][0] else 0.0 for d in dates],
                "Signal": signal[:, j],
            }
        )
        if name == truth.halted:
            for column in ("Open", "High", "Low"):
                frame.loc[halted_positions, column] = frame.loc[halted_positions, "Close"]
            frame.loc[halted_positions, "Volume"] = 0.0
        frame = frame.iloc[start:stop]

        # A vendor-style padded bar: every instrument present, nothing traded.
        position = dates.searchsorted(filler_date)
        if start < position < stop:
            pad = frame[frame["date"] < filler_date].iloc[[-1]].copy()
            pad["date"] = filler_date
            pad[["Open", "High", "Low"]] = pad["Close"].iloc[0]
            pad[["Volume", "Dividends", "Stock Splits"]] = 0.0
            frame = pd.concat([frame, pad]).sort_values("date")
        frame.to_parquet(snap1 / "prices" / f"{name}.parquet", index=False)

        pd.DataFrame(
            [{"symbol": name, "longName": f"Synthetic {name}", "sector": f"Sector{sector[j]}",
              "industry": f"Industry{sector[j]}{j % 2}", "financialCurrency": "USD" if name == truth.usd_reporter else "INR",
              "shares_outstanding": 1e8}]
        ).to_parquet(snap1 / "info" / f"{name}.parquet", index=False)

        share_dates = dates[np.arange(0, T, 60)]
        pd.DataFrame(
            {"symbol": name, "date": share_dates, "shares": 1e8 / (after[np.arange(0, T, 60)])}
        ).to_parquet(snap1 / "shares" / f"{name}.parquet", index=False)

        scale = (1.0 / truth.usd_inr) if name == truth.usd_reporter else 1.0
        for end in quarter_ends:
            statement_rows.append({"symbol": name, "line_item": "Total Revenue", "period_end": end,
                                   "value": 1e9 * (j + 1) * scale, "freq": "quarterly"})
            event = end + pd.Timedelta(days=30)
            if event <= dates[-1]:
                earnings_rows.append({"symbol": name, "announced_ist": event + pd.Timedelta(hours=16),
                                      "eps_estimate": 1.0, "eps_reported": 1.1, "surprise_pct": 10.0})
        for end in year_ends:
            statement_rows.append({"symbol": name, "line_item": "Total Revenue", "period_end": end,
                                   "value": 4e9 * (j + 1) * scale, "freq": "annual"})
            statement_rows.append({"symbol": name, "line_item": "Net Income", "period_end": end,
                                   "value": 4e8 * (j + 1) * scale, "freq": "annual"})

    earnings_rows.append({"symbol": instruments[0], "announced_ist": dates[-1] + pd.Timedelta(days=40),
                          "eps_estimate": 9.0, "eps_reported": np.nan, "surprise_pct": np.nan})
    statements = pd.DataFrame(statement_rows)
    statements.to_parquet(snap1 / "statements" / "all.parquet", index=False)
    pd.DataFrame(earnings_rows).to_parquet(snap1 / "earnings" / "all.parquet", index=False)
    pd.DataFrame({"date": pd.bdate_range("2014-01-01", dates[-1]), "Close": truth.usd_inr}).to_parquet(
        snap1 / "fx" / "USDINR.parquet", index=False
    )

    # The later snapshot changes one old annual figure: a restatement.
    truth.restated_value = 123e9
    later = statements.copy()
    changed = (later["symbol"] == truth.restated) & (later["freq"] == "annual") & (
        later["period_end"] == truth.restated_period) & (later["line_item"] == "Total Revenue")
    later.loc[changed, "value"] = truth.restated_value
    later.to_parquet(snap2 / "statements" / "all.parquet", index=False)

    manifest = {
        "id": dataset,
        "region": "IND",
        "currency": "INR",
        "start": str(dates[0].date()),
        "instruments": instruments,
        "universes": {"TOP10": {"size": 10, "rank_by": "adv60", "rebalance": "monthly"}},
        "tables": {
            "prices": {
                "kind": "prices",
                "source": "{snapshot}/prices/*.parquet",
                "price_basis": "raw",
                "columns": {"instrument": "symbol", "date": "date", "open": "Open", "high": "High", "low": "Low",
                            "close": "Close", "volume": "Volume", "dividend": "Dividends", "split": "Stock Splits"},
                "extra_fields": {"planted_signal": {"column": "Signal", "unit": "number", "description": "Planted signal"}},
            },
            "securities": {
                "kind": "securities",
                "source": "{snapshot}/info/*.parquet",
                "columns": {"instrument": "symbol", "name": "longName", "sector": "sector", "industry": "industry",
                            "subindustry": "industry", "statement_currency": "financialCurrency",
                            "shares_latest": "shares_outstanding"},
            },
            "shares": {"kind": "shares", "source": "{snapshot}/shares/*.parquet",
                       "columns": {"instrument": "symbol", "date": "date", "shares": "shares"}},
            "fx": {"kind": "fx", "source": "{snapshot}/fx/USDINR.parquet", "pair": "USD",
                   "columns": {"date": "date", "rate": "Close"}},
            "statements": {
                "kind": "fundamentals",
                "source": "{snapshot}/statements/*.parquet",
                "snapshot": "union",
                "columns": {"instrument": "symbol", "period_end": "period_end", "item": "line_item", "value": "value",
                            "freq": "freq"},
                "lag_days": {"annual": 60, "quarterly": 45},
                "max_age_days": {"annual": 460, "quarterly": 200},
                "suffix": {"annual": "_a", "quarterly": "_q"},
                "fields": {
                    "sales": {"items": ["Total Revenue"], "unit": "currency", "description": "Revenue"},
                    "net_income": {"items": ["Net Income"], "unit": "currency", "description": "Net income"},
                },
            },
            "earnings": {
                "kind": "events",
                "source": "{snapshot}/earnings/*.parquet",
                "columns": {"instrument": "symbol", "event_time": "announced_ist"},
                "available": "next_session_after_event",
                "require": "eps_reported",
                "max_age_days": 130,
                "fields": {
                    "eps_reported": {"column": "eps_reported", "unit": "currency_per_share", "description": "EPS"},
                },
            },
        },
    }
    datasets_dir().mkdir(parents=True, exist_ok=True)
    (datasets_dir() / f"{dataset}.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return truth
