"""Raw files -> curated Parquet tables, driven entirely by a dataset manifest.

Outputs in data/curated/<dataset>/:
  prices.parquet        date, instrument, open, high, low, close, volume, dividend, split, close_raw
  calendar.parquet      session dates, derived from the data
  securities.parquet    one row per instrument
  shares.parquet        date, instrument, shares_adj (current split basis, smoothed)
  fundamentals.parquet  instrument, field, period_end, available_date, value, max_age_days
  corrections.json      what was applied, and rows affected
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from alphasim.config import curated_dir, datasets_dir, raw_dir

MIN_ACTIVE_FRACTION_FOR_SESSION = 0.5
SHARES_MEDIAN_OBS = 21
_OHLC = ["open", "high", "low", "close"]


def load_manifest(dataset: str) -> dict:
    path = datasets_dir() / f"{dataset}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"No manifest at {path}")
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = ("id", "source", "fields", "universes") if manifest.get("adapter") == "daily_panel" else ("id", "start", "tables")
    for key in required:
        if key not in manifest:
            raise ValueError(f"{path.name}: missing required key '{key}'")
    return manifest


def _snapshots(dataset: str) -> list[str]:
    root = raw_dir(dataset)
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


def _read_one(path: str) -> pd.DataFrame:
    return pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_parquet(path)


def _read_table(dataset: str, table: dict) -> list[tuple[str, pd.DataFrame]]:
    """Return (snapshot_id, frame) pairs: one for 'latest' or no snapshot, several for 'union'."""
    pattern = table["source"]
    root = raw_dir(dataset)
    if "{snapshot}" not in pattern:
        snaps = [("", pattern)]
    else:
        names = _snapshots(dataset)
        if table.get("snapshot", "latest") == "latest":
            # The newest snapshot that actually has this table.
            names = [n for n in names if glob.glob(str(root / pattern.format(snapshot=n)))][-1:]
        snaps = [(n, pattern.format(snapshot=n)) for n in names]
    out = []
    for snap, pat in snaps:
        frames = [_read_one(f) for f in sorted(glob.glob(str(root / pat)))]
        frames = [f for f in frames if not f.empty]
        if frames:
            out.append((snap, pd.concat(frames, ignore_index=True)))
    return out


def _tables_of_kind(manifest: dict, kind: str) -> list[dict]:
    return [t for t in manifest["tables"].values() if t["kind"] == kind]


# ------------------------------------------------------------------ prices


def _clean_instrument(df: pd.DataFrame, corrections: list[dict], basis: str, applied: list[dict]) -> pd.DataFrame:
    """Clean one instrument's bars. Input is sorted by date with canonical columns."""
    df = df.reset_index(drop=True)
    instrument = df["instrument"].iloc[0]

    def record(c: dict, rows: int) -> None:
        applied.append({**c, "rows_affected": int(rows)})

    for c in corrections:
        when = pd.Timestamp(c["date"])
        action = c["action"]
        if action == "start_at":
            before = df["date"] < when
            record(c, before.sum())
            df = df[~before].reset_index(drop=True)
        elif action == "rescale_before":
            # Fixes a bad vendor adjustment, so it also feeds close_raw below.
            before = df["date"] < when
            df.loc[before, _OHLC + ["dividend"]] *= c["factor"]
            df.loc[before, "volume"] /= c["factor"]
            record(c, before.sum())
        elif action == "drop_bar":
            at = df["date"] == when
            df.loc[at, _OHLC + ["volume"]] = np.nan
            record(c, at.sum())
        elif action == "clear_fields":
            at = df["date"] == when
            df.loc[at, c["fields"]] = np.nan
            record(c, at.sum())
        elif action != "demerger":
            raise ValueError(f"{instrument}: unknown correction action '{action}'")

    # Forward product of splits strictly after each date.
    splits = df["split"].replace(0.0, 1.0).fillna(1.0).to_numpy()
    after = np.ones(len(df))
    if len(df) > 1:
        after[:-1] = np.cumprod(splits[::-1])[::-1][1:]

    if basis == "raw":
        df["close_raw"] = df["close"]
        df[_OHLC + ["dividend"]] = df[_OHLC + ["dividend"]].div(after, axis=0)
        df["volume"] = df["volume"] * after
    elif basis == "split_adjusted":
        df["close_raw"] = df["close"] * after
    else:
        raise ValueError(f"Unknown price_basis '{basis}'")
    df["split"] = splits

    # Zero-volume bars: an unchanged close is padding, a changed close keeps its price.
    zero_vol = df["volume"].fillna(0) <= 0
    unchanged = df["close"] == df["close"].shift(1)
    df.loc[zero_vol & unchanged, _OHLC + ["volume", "close_raw"]] = np.nan
    df.loc[zero_vol, "volume"] = np.nan
    df.loc[df["close"].isna(), _OHLC + ["volume", "close_raw"]] = np.nan

    traded = df["volume"].notna().to_numpy()
    if not traded.any():
        return df.iloc[0:0]
    df = df.iloc[int(traded.argmax()) : len(df) - int(traded[::-1].argmax())].reset_index(drop=True)

    # Demergers make the ex-date return zero. The close is used because Yahoo's ex-date
    # opens can be bad ticks (ADANIENT 2015-06-03 "opened" at 312 and closed at 60).
    for c in corrections:
        if c["action"] != "demerger":
            continue
        when = pd.Timestamp(c["date"])
        at = np.flatnonzero((df["date"] == when).to_numpy())
        prev = df.loc[(df["date"] < when) & df["close"].notna(), "close"]
        if len(at) == 0 or prev.empty:
            raise ValueError(f"{instrument}: demerger date {c['date']} not found in bars")
        factor = df["close"].iloc[at[0]] / prev.iloc[-1]
        before = df["date"] < when
        df.loc[before, _OHLC + ["dividend"]] *= factor
        record({**c, "factor": float(factor)}, before.sum())
    return df


def _curate_prices(manifest: dict, applied: list[dict]) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    table = _tables_of_kind(manifest, "prices")[0]
    frames = _read_table(manifest["id"], table)
    if not frames:
        raise FileNotFoundError(f"{manifest['id']}: no raw price files. Run: alphasim data fetch")
    raw = frames[-1][1]

    columns = table["columns"]
    extras = table.get("extra_fields", {})
    keep = {source: canonical for canonical, source in columns.items()}
    keep.update({spec["column"]: name for name, spec in extras.items()})
    df = raw[list(keep)].rename(columns=keep)
    for col, default in (("dividend", 0.0), ("split", 1.0)):
        if col not in df:
            df[col] = default
    df["dividend"] = df["dividend"].fillna(0.0)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    numeric = [c for c in df.columns if c not in ("date", "instrument")]
    df[numeric] = df[numeric].astype("float64")
    df["instrument"] = df["instrument"].astype(str)
    df = df.sort_values(["instrument", "date"]).drop_duplicates(["instrument", "date"], keep="last")

    by_instrument: dict[str, list[dict]] = {}
    for c in manifest.get("corrections", []):
        by_instrument.setdefault(c["instrument"], []).append(c)
    unknown = set(by_instrument) - set(df["instrument"].unique())
    if unknown:
        raise ValueError(f"Corrections name unknown instruments: {sorted(unknown)}")

    basis = table.get("price_basis", "raw")
    cleaned = [
        _clean_instrument(group, by_instrument.get(name, []), basis, applied)
        for name, group in df.groupby("instrument", sort=True)
    ]
    df = pd.concat([c for c in cleaned if not c.empty], ignore_index=True)
    df = df[df["date"] >= pd.Timestamp(manifest["start"])].reset_index(drop=True)

    # A session is a date where most instruments alive then have a real bar.
    window = df[df["close"].notna()].groupby("instrument")["date"].agg(["min", "max"])
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    alive = np.zeros(len(dates))
    for first, last in zip(window["min"], window["max"]):
        alive[dates.searchsorted(first) : dates.searchsorted(last, side="right")] += 1
    valid = df[df["close"].notna()].groupby("date").size().reindex(dates, fill_value=0).to_numpy()
    sessions = dates[valid >= MIN_ACTIVE_FRACTION_FOR_SESSION * np.maximum(alive, 1)]

    # Dividends on a dropped date would otherwise be lost, so roll them to the next session.
    next_session = sessions.searchsorted(df["date"])
    on_session = next_session < len(sessions)
    df = df[on_session].copy()
    df["session"] = sessions[next_session[on_session]]
    dropped_dividends = df.groupby(["instrument", "session"])["dividend"].transform("sum")
    df = df[df["date"].isin(sessions)].copy()
    df["dividend"] = dropped_dividends.loc[df.index]
    return df.drop(columns="session").reset_index(drop=True), sessions


# ------------------------------------------------------------------ securities, shares


def _curate_securities(manifest: dict, prices: pd.DataFrame) -> pd.DataFrame:
    tables = _tables_of_kind(manifest, "securities")
    names = sorted(prices["instrument"].unique())
    out = pd.DataFrame({"instrument": names})
    if tables:
        table = tables[0]
        frames = _read_table(manifest["id"], table)
        if frames:
            raw = frames[-1][1]
            for canonical, source in table["columns"].items():
                if canonical != "instrument":
                    raw[canonical] = raw[source]
            cols = ["instrument"] + [c for c in table["columns"] if c != "instrument"]
            raw["instrument"] = raw[table["columns"]["instrument"]].astype(str)
            out = out.merge(raw[cols], on="instrument", how="left")
            for name, code in table.get("statement_currency_overrides", {}).items():
                out.loc[out["instrument"] == name, "statement_currency"] = code
        isin_file = table.get("isin_file")
        if isin_file and (datasets_dir() / isin_file).exists():
            ref = pd.read_csv(datasets_dir() / isin_file)
            ref.columns = [c.strip() for c in ref.columns]
            ref = ref.rename(columns={"SYMBOL": "instrument", "ISIN NUMBER": "isin"})[["instrument", "isin"]]
            out = out.merge(ref.drop_duplicates("instrument"), on="instrument", how="left")
    span = prices[prices["close"].notna()].groupby("instrument")["date"].agg(first_date="min", last_date="max")
    return out.merge(span, left_on="instrument", right_index=True, how="left")


def _curate_shares(manifest: dict, prices: pd.DataFrame) -> pd.DataFrame:
    """Rebase share counts to today's split basis, then take a trailing median.

    Rebasing removes real splits, and the median absorbs Yahoo's flip-flopping and
    split updates that arrive weeks late. It looks backward only.
    """
    empty = pd.DataFrame(columns=["instrument", "date", "shares_adj"])
    tables = _tables_of_kind(manifest, "shares")
    frames = _read_table(manifest["id"], tables[0]) if tables else []
    if not frames:
        return empty
    columns = tables[0]["columns"]
    raw = frames[-1][1].rename(columns={v: k for k, v in columns.items()})[["instrument", "date", "shares"]]
    raw["date"] = pd.to_datetime(raw["date"]).astype("datetime64[ns]")
    raw["instrument"] = raw["instrument"].astype(str)
    splits = prices[prices["split"] != 1.0]

    out = []
    for name, group in raw.dropna(subset=["shares"]).sort_values("date").groupby("instrument"):
        events = splits[splits["instrument"] == name]
        factor = np.ones(len(group))
        for when, ratio in zip(events["date"], events["split"]):
            factor[(group["date"] < when).to_numpy()] *= ratio
        adjusted = pd.Series(group["shares"].to_numpy() * factor)
        smoothed = adjusted.rolling(SHARES_MEDIAN_OBS, min_periods=1).median()
        out.append(pd.DataFrame({"instrument": name, "date": group["date"].to_numpy(), "shares_adj": smoothed.to_numpy()}))
    return pd.concat(out, ignore_index=True) if out else empty


# ------------------------------------------------------------------ fundamentals, events


def _fx_series(manifest: dict) -> dict[str, pd.Series]:
    out = {}
    for table in _tables_of_kind(manifest, "fx"):
        frames = _read_table(manifest["id"], table)
        if frames:
            raw = frames[-1][1]
            series = pd.Series(
                raw[table["columns"]["rate"]].to_numpy(dtype=float),
                index=pd.to_datetime(raw[table["columns"]["date"]]).astype("datetime64[ns]"),
            ).dropna().sort_index()
            out[table["pair"]] = series[~series.index.duplicated(keep="last")]
    return out


def _to_home_currency(rows: pd.DataFrame, securities: pd.DataFrame, fx: dict[str, pd.Series], home: str) -> pd.DataFrame:
    """Convert monetary rows at the period-end rate, using each company's statement currency."""
    if "statement_currency" not in securities:
        return rows
    currency = securities.set_index("instrument")["statement_currency"]
    rows = rows.copy()
    rows["currency"] = rows["instrument"].map(currency).fillna(home)
    foreign = (rows["currency"] != home) & rows["unit"].isin(["currency", "currency_per_share"])
    for code, group in rows[foreign].groupby("currency"):
        if code not in fx:
            # A silent unconverted value would be wrong by ~90x, so drop it instead.
            rows.loc[group.index, "value"] = np.nan
            continue
        series = fx[code]
        position = series.index.searchsorted(group["period_end"], side="right") - 1
        rate = np.where(position >= 0, series.to_numpy()[np.maximum(position, 0)], np.nan)
        rows.loc[group.index, "value"] = group["value"].to_numpy() * rate
    return rows.dropna(subset=["value"])


def _curate_statements(manifest: dict, table: dict, securities: pd.DataFrame, fx: dict) -> list[pd.DataFrame]:
    columns = table["columns"]
    snapshots = _read_table(manifest["id"], table)
    item_to_fields = []
    for field, spec in table["fields"].items():
        for priority, item in enumerate(spec["items"]):
            item_to_fields.append({"item": item, "base": field, "priority": priority, "unit": spec["unit"]})
    mapping = pd.DataFrame(item_to_fields)

    collected = []
    for order, (snapshot, raw) in enumerate(snapshots):
        df = raw.rename(columns={v: k for k, v in columns.items()})[list(columns)]
        df["instrument"] = df["instrument"].astype(str)
        df["period_end"] = pd.to_datetime(df["period_end"]).astype("datetime64[ns]")
        df = df.merge(mapping, on="item").dropna(subset=["value"])
        # For fallback lists, the first listed item present for that period wins.
        df = df.sort_values("priority").drop_duplicates(["instrument", "base", "freq", "period_end"])
        df["snapshot_order"] = order
        df["snapshot"] = snapshot
        collected.append(df)
    if not collected:
        return []
    rows = pd.concat(collected, ignore_index=True)
    rows["field"] = rows["base"] + rows["freq"].map(table["suffix"])
    rows["lag"] = pd.to_timedelta(rows["freq"].map(table["lag_days"]), unit="D")
    rows["max_age_days"] = rows["freq"].map(table["max_age_days"])
    rows = rows.sort_values("snapshot_order")

    # First sighting: period end + filing lag. A later changed value is a restatement,
    # which the market can only be assumed to know from the snapshot that shows it.
    key = ["instrument", "field", "period_end"]
    rows["previous"] = rows.groupby(key)["value"].shift(1)
    rows["seen_before"] = rows.groupby(key).cumcount() > 0
    rows = rows[~rows["seen_before"] | (rows["value"] != rows["previous"])].copy()
    rows["available_date"] = rows["period_end"] + rows["lag"]
    restated = rows["seen_before"]
    rows.loc[restated, "available_date"] = pd.to_datetime(rows.loc[restated, "snapshot"]).astype("datetime64[ns]")

    rows = _to_home_currency(rows, securities, fx, manifest.get("currency", "INR"))
    keep = ["instrument", "field", "period_end", "available_date", "value", "max_age_days", "unit"]
    return [rows[keep]]


def _curate_events(manifest: dict, table: dict) -> list[pd.DataFrame]:
    frames = _read_table(manifest["id"], table)
    if not frames:
        return []
    raw = frames[-1][1]
    columns = table["columns"]
    raw = raw[~raw[columns["instrument"]].astype(str).isin(table.get("exclude_instruments", []))]
    required = table.get("require")
    if required:
        raw = raw[raw[required].notna()]
    stamp = pd.to_datetime(raw[columns["event_time"]]).astype("datetime64[ns]")
    day = stamp.dt.normalize()
    if table.get("available") != "next_session_after_event":
        raise ValueError(f"Unknown event availability rule: {table.get('available')}")
    out = []
    for field, spec in table["fields"].items():
        out.append(
            pd.DataFrame(
                {
                    "instrument": raw[columns["instrument"]].astype(str).to_numpy(),
                    "field": field,
                    "period_end": day.to_numpy(),
                    # One calendar day later resolves to the first session strictly after the event.
                    "available_date": (day + pd.Timedelta(days=1)).to_numpy(),
                    "value": pd.to_numeric(raw[spec["column"]], errors="coerce").to_numpy(dtype=float),
                    "max_age_days": table["max_age_days"],
                    "unit": spec["unit"],
                }
            ).dropna(subset=["value"])
        )
    return out


# ------------------------------------------------------------------ entry point


def curate(dataset: str) -> Path:
    manifest = load_manifest(dataset)
    if manifest.get("adapter") == "daily_panel":
        from alphasim.data import daily_panel

        return daily_panel.curate(dataset, manifest)
    out = curated_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)

    applied: list[dict] = []
    prices, sessions = _curate_prices(manifest, applied)
    securities = _curate_securities(manifest, prices)
    shares = _curate_shares(manifest, prices)
    fx = _fx_series(manifest)

    parts: list[pd.DataFrame] = []
    for table in _tables_of_kind(manifest, "fundamentals"):
        parts += _curate_statements(manifest, table, securities, fx)
    for table in _tables_of_kind(manifest, "events"):
        parts += _curate_events(manifest, table)
    known = set(prices["instrument"].unique())
    fundamentals = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["instrument", "field", "period_end", "available_date", "value", "max_age_days", "unit"])
    )
    fundamentals = fundamentals[fundamentals["instrument"].isin(known)].sort_values(
        ["instrument", "field", "available_date", "period_end"]
    )

    prices.to_parquet(out / "prices.parquet", index=False)
    pd.DataFrame({"date": sessions}).to_parquet(out / "calendar.parquet", index=False)
    securities.to_parquet(out / "securities.parquet", index=False)
    shares.to_parquet(out / "shares.parquet", index=False)
    fundamentals.to_parquet(out / "fundamentals.parquet", index=False)
    (out / "corrections.json").write_text(json.dumps(applied, indent=1, default=str))
    return out
