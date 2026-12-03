"""Adapter for ready-made daily panels: one CSV row per instrument per session.

curate(): read only the columns the manifest uses from the source (a .csv, or a .csv inside
a .zip), check keys and point-in-time dates, and store typed parquet in data/curated/<dataset>/.
The source is re-read only when it or the manifest changes.

build(): scatter each column into a dates x instruments matrix and derive the standard fields
(returns, vwap, turnover, adv20, sharesout, cap, groups), universes and the short-eligible mask.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from alphasim.config import curated_dir, home
from alphasim.data.panels import ADV_MIN_PERIODS, ADV_WINDOW, FieldSet, write_build

# Columns the derived fields need, beyond what the manifest's field list names.
_DERIVED_INPUTS = [
    "close", "adj_close", "tr_1d", "div_ps", "traded_value", "volume",
    "shares_outstanding", "mcap_inr", "shares_screener_pit",
    "fa_available_date", "fq_available_date", "fa_period", "fq_period", "fq_pub_source", "fa_pub_source",
]
_TEXT = {"symbol", "series", "isin", "fq_pub_source", "fa_pub_source"}
_DATES = {"fa_available_date", "fq_available_date", "fa_period", "fq_period"}
_BOOLS = {"is_fo", "in_fo_ban", "ret_suspect", "univ_liq200", "univ_liq500", "univ_liq1000"}


def _source(manifest: dict) -> tuple[Path, str | None]:
    path = home() / manifest["source"]["path"]
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")
    return path, manifest["source"].get("member")


def _columns(manifest: dict) -> list[str]:
    s = manifest["source"]
    wanted = [s["date"], s["instrument"], s["symbol"], "series", "isin"]
    wanted += [f["column"] for f in manifest["fields"].values()]
    for spec in manifest.get("vector_fields", {}).values():
        wanted += [spec["column"], spec["period"]]
    wanted += _DERIVED_INPUTS
    wanted += [manifest["universes"]["rank_column"]]
    if "short_eligible" in manifest:
        wanted += [manifest["short_eligible"]["column"], manifest["short_eligible"]["unless"]]
    return list(dict.fromkeys(wanted))


def _fingerprint(manifest: dict, path: Path) -> str:
    stat = path.stat()
    h = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode())
    h.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def _read(path: Path, member: str | None, columns: list[str], date_column: str) -> pa.Table:
    types = {}
    for c in columns:
        if c in _TEXT or c == columns[1]:
            types[c] = pa.string()
        elif c in _DATES or c == date_column:
            types[c] = pa.timestamp("s")
        elif c in _BOOLS:
            types[c] = pa.bool_()
        else:
            types[c] = pa.float64()
    convert = pacsv.ConvertOptions(include_columns=columns, column_types=types, strings_can_be_null=True)
    read = pacsv.ReadOptions(block_size=64 << 20)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z, z.open(member or z.namelist()[0]) as f:
            return pacsv.read_csv(f, read_options=read, convert_options=convert)
    return pacsv.read_csv(path, read_options=read, convert_options=convert)


def curate(dataset: str, manifest: dict) -> Path:
    path, member = _source(manifest)
    out = curated_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "_source.json"
    fingerprint = _fingerprint(manifest, path)
    if stamp.exists() and json.loads(stamp.read_text()).get("fingerprint") == fingerprint:
        return out

    s = manifest["source"]
    columns = _columns(manifest)
    table = _read(path, member, columns, s["date"])
    df = table.to_pandas()
    del table
    df = df.rename(columns={s["date"]: "date", s["instrument"]: "instrument_id", s["symbol"]: "symbol"})
    df["date"] = df["date"].astype("datetime64[s]")

    duplicates = int(df.duplicated(["date", "instrument_id"]).sum())
    if duplicates:
        raise ValueError(f"{duplicates} duplicate (date, instrument) rows in {path.name}")
    # A fundamental value must not appear before its publication date.
    leaks = {}
    for prefix in ("fa", "fq"):
        available = df[f"{prefix}_available_date"]
        leaks[prefix] = int((available.notna() & (available > df["date"])).sum())
    if any(leaks.values()):
        raise ValueError(f"Fundamentals appear before their publication date: {leaks}")

    df = df.sort_values(["instrument_id", "date"], kind="stable").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out / "rows.parquet", compression="zstd")

    last = df.groupby("instrument_id", sort=True).agg(
        symbol=("symbol", "last"), isin=("isin", "last"), first_date=("date", "min"), last_date=("date", "max"),
        rows=("date", "size"), best_rank=(manifest["universes"]["rank_column"], "min"),
    ).reset_index()
    # Display name: the latest symbol, made unique if two instruments ever share one.
    clash = last["symbol"].duplicated(keep=False)
    last["instrument"] = np.where(clash, last["symbol"] + "_" + last["instrument_id"].str[-4:], last["symbol"])
    last.to_parquet(out / "securities.parquet", index=False)
    pd.DataFrame({"date": np.sort(df["date"].unique())}).to_parquet(out / "calendar.parquet", index=False)
    stamp.write_text(json.dumps({"fingerprint": fingerprint, "rows": len(df), "source": str(path)}))
    return out


def _scatter(values: np.ndarray, t: np.ndarray, j: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.full(shape, np.nan)
    out[t, j] = values
    return out


def _month_ffill(panel: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Carry a monthly value across sessions with no row, without crossing a month end."""
    frame = pd.DataFrame(panel, index=dates)
    return frame.groupby(dates.to_period("M")).ffill().to_numpy()


def _groups(manifest: dict, securities: pd.DataFrame, n_dates: int) -> dict[str, tuple[np.ndarray, list[str]]]:
    spec = manifest.get("groups", {})
    path = home() / spec["file"] if spec.get("file") else None
    if path is None or not path.exists():
        return {}
    labels = pd.read_parquet(path).set_index("instrument_id")
    out = {}
    for level, column in (("sector", "sector"), ("industry", "industry"), ("subindustry", "industry")):
        if column not in labels:
            continue
        named = labels[column].reindex(securities["instrument_id"]).replace("", np.nan)
        names = sorted(named.dropna().unique())
        codes = named.map({n: i for i, n in enumerate(names)}).to_numpy(dtype=np.float64)  # NaN = unknown.
        out[level] = (np.tile(codes, (n_dates, 1)), names)
    return out


def _history_vector(rows: pd.DataFrame, spec: dict, t: np.ndarray, j: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The last `length` distinct periods' values known on each row's date, newest period first.

    Built only from rows up to that date, so it's point-in-time: a period enters the vector on the
    first row that shows it, and a restated value replaces the old one from the row that shows it.
    """
    length = int(spec["length"])
    out = np.full((*shape, length), np.nan)
    frame = pd.DataFrame({"i": rows["instrument_id"].to_numpy(), "period": rows[spec["period"]].to_numpy(),
                          "value": rows[spec["column"]].to_numpy(dtype=np.float64, na_value=np.nan) * float(spec.get("scale", 1.0)),
                          "t": t, "j": j})
    frame = frame[frame["period"].notna() & frame["value"].notna()]
    for _, group in frame.groupby("i", sort=False):  # Rows are already in date order per instrument.
        known: dict = {}
        for period, value, ti, ji in zip(group["period"].to_numpy(), group["value"].to_numpy(), group["t"].to_numpy(), group["j"].to_numpy()):
            known[period] = value
            latest = sorted(known, reverse=True)[:length]
            out[ti, ji, : len(latest)] = [known[p] for p in latest]
    return out


def build(dataset: str, version: str, manifest: dict) -> Path:
    curated = curated_dir(dataset)
    rows = pd.read_parquet(curated / "rows.parquet")
    securities = pd.read_parquet(curated / "securities.parquet")
    dates = pd.DatetimeIndex(pd.read_parquet(curated / "calendar.parquet")["date"])
    instruments = securities["instrument"].tolist()
    shape = (len(dates), len(instruments))
    t = dates.get_indexer(rows["date"])
    j = securities.set_index("instrument_id").index.get_indexer(rows["instrument_id"])

    def col(name: str) -> np.ndarray:
        values = rows[name]
        if values.dtype == bool or values.dtype == object:
            values = values.astype("float64")
        return _scatter(values.to_numpy(dtype=np.float64, na_value=np.nan), t, j, shape)

    fields = FieldSet(dates)
    for name, spec in manifest["fields"].items():
        values = col(spec["column"])
        if "scale" in spec:
            values = values * float(spec["scale"])
        fields.add(name, values, "matrix", spec.get("category", "other"), spec.get("unit", "number"),
                   spec.get("description", name))

    for name, spec in manifest.get("vector_fields", {}).items():
        fields.add(name, _history_vector(rows, spec, t, j, shape), "vector", spec.get("category", "other"),
                   spec.get("unit", "number"), spec.get("description", name), length=int(spec["length"]))

    close, close_raw = fields.arrays["close"], fields.arrays["close_raw"]
    factor = close / close_raw  # Adjustment for later corporate actions; 1 when there were none.
    volume_raw = col("volume")
    traded = col("traded_value")
    fields.add("returns", col("tr_1d"), "matrix", "price", "ratio",
               "Daily total return including dividends, close to close (from the previous traded session)")
    fields.add("dividend", col("div_ps") * factor, "matrix", "price", "price",
               "Cash dividend per adjusted share going ex on this date")
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = np.where(volume_raw > 0, traded / volume_raw, np.nan) * factor
    fields.add("vwap", vwap, "matrix", "price", "price", "Volume-weighted average price, adjusted")
    fields.add("turnover", traded, "matrix", "volume", "currency", "Traded value in INR")
    fields.add("adv20", pd.DataFrame(traded).rolling(ADV_WINDOW, min_periods=ADV_MIN_PERIODS).mean().to_numpy(),
               "matrix", "volume", "currency", "Average traded value over the last 20 sessions, in INR")

    shares_now = col("shares_outstanding")
    shares_raw = np.where(np.isnan(shares_now), col("shares_screener_pit"), shares_now)
    fields.add("sharesout", shares_raw / factor, "matrix", "fundamental", "shares",
               "Shares outstanding on today's share basis. NSE count from Feb 2024, Screener's before that (about 200 companies)")
    mcap = col("mcap_inr")
    fields.add("cap", np.where(np.isnan(mcap), shares_raw * close_raw, mcap), "matrix", "fundamental", "currency",
               "Market capitalisation in INR")

    for prefix, suffix in (("fq", "q"), ("fa", "a")):
        available = rows[f"{prefix}_available_date"]
        age = (rows["date"] - available).dt.days.to_numpy(dtype=np.float64, na_value=np.nan)
        fields.add(f"days_since_results_{suffix}", _scatter(age, t, j, shape), "matrix", "event", "number",
                   f"Calendar days since the latest {'quarterly' if suffix == 'q' else 'annual'} results were published")

    for level, (codes, names) in _groups(manifest, securities, len(dates)).items():
        description = (f"Current Yahoo {level if level != 'subindustry' else 'industry'} label, applied to all history; "
                       "NaN where Yahoo has none")
        fields.add(level, codes, "group", "group", "group", description, labels=names)
    fields.add("market", np.zeros(shape), "group", "group", "group", "All instruments in one group", labels=["ALL"])

    valid = ~np.isnan(close)
    listed = np.maximum.accumulate(valid, axis=0) & np.maximum.accumulate(valid[::-1], axis=0)[::-1]
    universes = {"ALL": listed}
    rank = _month_ffill(col(manifest["universes"]["rank_column"]), dates)
    for name, size in manifest["universes"]["sizes"].items():
        universes[name] = listed & (np.nan_to_num(rank, nan=np.inf) <= size)

    masks = {}
    if "short_eligible" in manifest:
        spec = manifest["short_eligible"]
        eligible = col(spec["column"]) == 1
        if spec.get("unless"):
            eligible &= ~(col(spec["unless"]) == 1)
        masks["short_eligible"] = eligible
        universes["FNO"] = listed & (col(spec["column"]) == 1)

    return write_build(dataset, version, manifest, instruments, fields, universes, masks)
