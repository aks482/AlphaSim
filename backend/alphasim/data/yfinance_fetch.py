"""Download raw data from Yahoo Finance into data/raw/<dataset>/<fetch_id>/.

Each fetch is a dated snapshot and is never modified afterwards. Keeping old
snapshots matters: Yahoo only serves the latest few years of statements, so the
union of snapshots accumulates history and records when a value was first seen.

Yahoo facts this code relies on (checked against live responses):
  * `Close` is split-adjusted even with auto_adjust=False; `Adj Close` also
    removes dividends. Volume is split-adjusted too.
  * The newest bar can be incomplete (open/high/low present, close NaN).
  * Statement index dates are period ends; earnings timestamps are US Eastern.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from alphasim.config import raw_dir

_STATEMENTS = {
    "income": ("income_stmt", "quarterly_income_stmt"),
    "balance": ("balance_sheet", "quarterly_balance_sheet"),
    "cashflow": ("cashflow", "quarterly_cashflow"),
}
_INFO_KEYS = ["longName", "sector", "industry", "currency", "financialCurrency", "exchange", "quoteType"]


def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _naive_ist(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    return idx


def _fetch_prices(ticker: yf.Ticker, symbol: str) -> pd.DataFrame:
    h = ticker.history(period="max", interval="1d", auto_adjust=False, actions=True, repair=False)
    if h.empty:
        raise LookupError("no price data")
    h = h.copy()
    h.index = _naive_ist(h.index).normalize()
    h.index.name = "date"
    out = h.reset_index()
    out.insert(1, "symbol", symbol)
    return out


def _fetch_statements(ticker: yf.Ticker, symbol: str, errors: dict) -> pd.DataFrame:
    frames = []
    for statement, (annual_attr, quarterly_attr) in _STATEMENTS.items():
        for freq, attr in (("annual", annual_attr), ("quarterly", quarterly_attr)):
            try:
                df = getattr(ticker, attr)
            except Exception as exc:  # Yahoo fails per-statement; keep the others.
                errors[f"{statement}_{freq}"] = str(exc)
                continue
            if df is None or df.empty:
                continue
            long = df.rename_axis("line_item").reset_index().melt(
                id_vars="line_item", var_name="period_end", value_name="value"
            )
            long["statement"] = statement
            long["freq"] = freq
            frames.append(long.dropna(subset=["value"]))
    if not frames:
        return pd.DataFrame(columns=["symbol", "line_item", "period_end", "value", "statement", "freq"])
    out = pd.concat(frames, ignore_index=True)
    out["period_end"] = pd.to_datetime(out["period_end"])
    out["value"] = out["value"].astype(float)
    out.insert(0, "symbol", symbol)
    return out


def _fetch_earnings(ticker: yf.Ticker, symbol: str) -> pd.DataFrame:
    e = ticker.get_earnings_dates(limit=100)
    if e is None or e.empty:
        return pd.DataFrame(columns=["symbol", "announced_ist", "eps_estimate", "eps_reported", "surprise_pct"])
    e = e.reset_index()
    stamp = pd.DatetimeIndex(e.iloc[:, 0])
    out = pd.DataFrame(
        {
            "symbol": symbol,
            "announced_ist": stamp.tz_convert("Asia/Kolkata").tz_localize(None),
            "eps_estimate": pd.to_numeric(e.get("EPS Estimate"), errors="coerce"),
            "eps_reported": pd.to_numeric(e.get("Reported EPS"), errors="coerce"),
            "surprise_pct": pd.to_numeric(e.get("Surprise(%)"), errors="coerce"),
        }
    )
    return out


def _fetch_shares(ticker: yf.Ticker, symbol: str) -> pd.DataFrame:
    s = ticker.get_shares_full(start="2000-01-01")
    if s is None or len(s) == 0:
        return pd.DataFrame(columns=["symbol", "date", "shares"])
    idx = _naive_ist(s.index).normalize()
    out = pd.DataFrame({"symbol": symbol, "date": idx, "shares": pd.to_numeric(s.values, errors="coerce")})
    return out.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def _fetch_info(ticker: yf.Ticker, symbol: str) -> pd.DataFrame:
    info = ticker.get_info() or {}
    row = {"symbol": symbol, **{k: info.get(k) for k in _INFO_KEYS}}
    row["shares_outstanding"] = info.get("sharesOutstanding")
    return pd.DataFrame([row])


def fetch_symbol(symbol: str, suffix: str, out: Path) -> dict:
    """Fetch one symbol. Only a price failure fails the symbol; the rest are recorded."""
    ticker = yf.Ticker(symbol + suffix)
    prices = _fetch_prices(ticker, symbol)
    _write_atomic(prices, out / "prices" / f"{symbol}.parquet")

    errors: dict[str, str] = {}
    _write_atomic(_fetch_statements(ticker, symbol, errors), out / "statements" / f"{symbol}.parquet")
    for name, fn in (("earnings", _fetch_earnings), ("shares", _fetch_shares), ("info", _fetch_info)):
        if name == "earnings" and "&" in symbol:
            # yfinance doesn't escape '&' here, so "M&M.NS" silently returns ticker "M" (Macy's).
            errors[name] = "skipped: '&' in symbol returns another company's earnings"
            continue
        try:
            _write_atomic(fn(ticker, symbol), out / name / f"{symbol}.parquet")
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return {
        "status": "ok",
        "rows": len(prices),
        "first": str(prices["date"].min().date()),
        "last": str(prices["date"].max().date()),
        "errors": errors,
    }


def _fetch_fx(ticker_symbol: str) -> pd.DataFrame:
    h = yf.Ticker(ticker_symbol).history(period="max", interval="1d", auto_adjust=False)
    if h.empty:
        raise LookupError(f"no FX data for {ticker_symbol}")
    idx = pd.DatetimeIndex(h.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return pd.DataFrame({"date": idx.normalize(), "Close": h["Close"].to_numpy(dtype=float)}).dropna()


def fetch(
    dataset: str,
    symbols: list[str],
    suffix: str = ".NS",
    fx: dict[str, str] | None = None,
    fetch_id: str | None = None,
    delay_seconds: float = 0.5,
    retries: int = 2,
    log=print,
) -> Path:
    """Fetch symbols into a snapshot folder. Re-running the same fetch_id resumes it."""
    fetch_id = fetch_id or date.today().isoformat()
    out = raw_dir(dataset) / fetch_id
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}

    for name, ticker_symbol in (fx or {}).items():
        path = out / "fx" / f"{name}.parquet"
        if not path.exists():
            _write_atomic(_fetch_fx(ticker_symbol), path)
            log(f"fx {name}: ok")

    for i, symbol in enumerate(symbols, 1):
        if status.get(symbol, {}).get("status") == "ok":
            continue
        for attempt in range(retries + 1):
            try:
                status[symbol] = fetch_symbol(symbol, suffix, out)
                break
            except LookupError as exc:  # A dead ticker will not recover on retry.
                status[symbol] = {"status": "failed", "error": str(exc)}
                break
            except Exception as exc:
                status[symbol] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                if attempt < retries:
                    time.sleep(2.0 * (attempt + 1))
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=1))
        os.replace(tmp, status_path)
        s = status[symbol]
        log(f"[{i}/{len(symbols)}] {symbol}: {s['status']} {s.get('rows', s.get('error', ''))} {s.get('errors') or ''}")
        time.sleep(delay_seconds)
    return out


def fetch_labels(symbols: dict[str, str], suffix: str, out: Path, workers: int = 4) -> pd.DataFrame:
    """Sector and industry per instrument from Yahoo's company info.

    symbols maps instrument_id -> NSE symbol. Answers are cached one line per symbol in
    out.with_suffix('.jsonl'), so an interrupted run resumes; a symbol Yahoo doesn't know is
    recorded with empty labels and not retried.
    """
    from concurrent.futures import ThreadPoolExecutor

    cache = out.with_suffix(".jsonl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["instrument_id"]] = row

    def one(item: tuple[str, str]) -> dict:
        instrument_id, symbol = item
        for attempt in range(3):
            try:
                info = yf.Ticker(symbol + suffix).get_info() or {}
                return {"instrument_id": instrument_id, "symbol": symbol,
                        "sector": info.get("sector") or "", "industry": info.get("industry") or ""}
            except Exception as exc:  # Rate limits and network errors: back off, then give up.
                if "404" in str(exc) or "Not Found" in str(exc):
                    break
                time.sleep(5 * (attempt + 1))
        return {"instrument_id": instrument_id, "symbol": symbol, "sector": "", "industry": ""}

    todo = [(i, s) for i, s in symbols.items() if i not in done]
    with open(cache, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        for n, row in enumerate(pool.map(one, todo), 1):
            done[row["instrument_id"]] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"labels: {n}/{len(todo)}", flush=True)
    frame = pd.DataFrame(list(done.values()))
    _write_atomic(frame, out)
    return frame
