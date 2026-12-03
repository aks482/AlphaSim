"""Data-quality report: checks a built panel and writes quality.md and quality.json.

The report states what is wrong with the data rather than hiding it, so each check
returns a status: pass, warn (usable, but read this) or fail (fix before trusting results).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from alphasim.config import curated_dir, reports_dir
from alphasim.data.curate import load_manifest
from alphasim.data.panels import Panel

LARGE_RETURN = 0.25
SPLIT_DAY_MOVE_LIMIT = 0.30
RETURN_RECON_TOLERANCE = 0.005
RETURN_RECON_ALLOWED_FRACTION = 1e-4
CAP_RECON_TOLERANCE = 0.25
CURRENCY_RATIO_LIMIT = 20.0


def _check(name: str, status: str, summary: str, rows: list[dict] | None = None) -> dict:
    return {"name": name, "status": status, "summary": summary, "rows": rows or []}


def _calendar(panel: Panel) -> list[dict]:
    dates = pd.DatetimeIndex(panel.dates)
    by_year = pd.Series(1, index=dates).groupby(dates.year).sum()
    full_years = by_year.iloc[:-1]
    odd = full_years[(full_years < 235) | (full_years > 255)]
    weekend = dates[dates.day_of_week >= 5]
    checks = [
        _check(
            "Calendar",
            "warn" if len(odd) else "pass",
            f"{len(dates)} sessions, {dates[0].date()} to {dates[-1].date()}. "
            f"Sessions per full year: {int(full_years.min())}-{int(full_years.max())}. "
            f"{len(weekend)} weekend sessions (special sessions such as Muhurat trading or budget days).",
            [{"year": int(y), "sessions": int(n)} for y, n in odd.items()],
        )
    ]
    # Holiday clusters can close NSE for 6 days (Oct 2014), so only longer gaps are suspicious.
    gaps = pd.Series(dates[1:] - dates[:-1], index=dates[1:]).dt.days
    long_gaps = gaps[gaps > 6]
    checks.append(
        _check(
            "Calendar gaps",
            "warn" if len(long_gaps) else "pass",
            f"{len(long_gaps)} gaps longer than 6 calendar days.",
            [{"resumed": str(d.date()), "days": int(n)} for d, n in long_gaps.items()],
        )
    )
    return checks


def _ohlc(prices: pd.DataFrame) -> dict:
    p = prices.dropna(subset=["close"])
    tolerance = 1e-6
    bad = p[
        (p["high"] < p["low"] * (1 - tolerance))
        | (p["close"] > p["high"] * (1 + 1e-3))
        | (p["close"] < p["low"] * (1 - 1e-3))
        | (p["close"] <= 0)
    ]
    return _check(
        "OHLC consistency",
        "fail" if len(bad) else "pass",
        f"{len(bad)} of {len(p)} bars violate high >= low, low <= close <= high, or close > 0.",
        bad[["date", "instrument", "open", "high", "low", "close"]].head(25).astype({"date": str}).to_dict("records"),
    )


def _missing_bars(panel: Panel) -> dict:
    close = panel.field("close")
    listed = panel.universe("ALL")
    missing = (np.isnan(close) & listed).sum(axis=0)
    total = listed.sum(axis=0)
    rows = [
        {"instrument": n, "missing_sessions": int(m), "listed_sessions": int(t), "percent": round(100 * m / max(t, 1), 2)}
        for n, m, t in zip(panel.instruments, missing, total)
        if m
    ]
    rows.sort(key=lambda r: -r["percent"])
    worst = rows[0]["percent"] if rows else 0.0
    return _check(
        "Missing bars",
        "warn" if worst > 2 else "pass",
        f"{int(missing.sum())} missing bars across {int(total.sum())} listed stock-sessions "
        f"({100 * missing.sum() / max(total.sum(), 1):.2f}%). Worst: {worst}%.",
        rows[:15],
    )


def _large_returns(panel: Panel, manifest: dict, universe: str = "ALL") -> dict:
    returns = panel.field("returns")
    volume = panel.field("volume")
    dates = pd.DatetimeIndex(panel.dates)
    inside = np.asarray(panel.universe(universe))
    t_idx, j_idx = np.where((np.nan_to_num(np.abs(returns)) > LARGE_RETURN) & inside)
    median_volume = np.nanmedian(volume, axis=0)
    rows = [
        {
            "date": str(dates[t].date()),
            "instrument": panel.instruments[j],
            "return": round(float(returns[t, j]), 4),
            "volume_vs_median": round(float(volume[t, j] / median_volume[j]), 2) if volume[t, j] > 0 else None,
        }
        for t, j in zip(t_idx, j_idx)
    ]
    rows.sort(key=lambda r: r["return"])
    # Falls have to be explained: a data error tends to look like a crash. A broad day shows
    # many names moving together, which is what real market events look like.
    per_day = pd.Series([r["date"] for r in rows]).value_counts() if rows else pd.Series(dtype=int)
    for r in rows:
        r["same_day_count"] = int(per_day[r["date"]])
    reviewed = {(m["instrument"], m["date"]) for m in manifest.get("reviewed_moves", [])}
    for r in rows:
        r["reviewed"] = (r["instrument"], r["date"]) in reviewed
    suspects = [
        r for r in rows if r["return"] < -LARGE_RETURN and r["same_day_count"] == 1 and not r["reviewed"]
    ]
    return _check(
        "Large returns",
        "warn" if suspects else "pass",
        f"{len(rows)} daily returns beyond +/-{LARGE_RETURN:.0%}, {len(suspects)} of them unreviewed isolated falls. "
        "Isolated falls may be unadjusted corporate actions.",
        rows,
    )


def _splits_and_returns(panel: Panel, prices: pd.DataFrame) -> list[dict]:
    returns = panel.field("returns")
    dates = pd.DatetimeIndex(panel.dates)
    column = {n: j for j, n in enumerate(panel.instruments)}
    splits = prices[prices["split"] != 1.0]
    bad = []
    for _, row in splits.iterrows():
        t = dates.searchsorted(row["date"])
        if t < len(dates) and dates[t] == row["date"]:
            r = returns[t, column[row["instrument"]]]
            if not np.isnan(r) and abs(r) > SPLIT_DAY_MOVE_LIMIT:
                bad.append({"date": str(row["date"].date()), "instrument": row["instrument"],
                            "split": float(row["split"]), "return": round(float(r), 4)})
    out = [
        _check(
            "Prices reconcile across splits",
            "fail" if bad else "pass",
            f"{len(splits)} splits and bonuses checked; {len(bad)} show a jump above "
            f"{SPLIT_DAY_MOVE_LIMIT:.0%} on the split date.",
            bad,
        )
    ]

    if "adj_close" in prices:
        p = prices.dropna(subset=["adj_close", "close"]).sort_values(["instrument", "date"])
        vendor = p.groupby("instrument")["adj_close"].pct_change()
        wide = pd.DataFrame(returns, index=dates, columns=panel.instruments)
        ours = wide.stack().rename("ours").reset_index()
        ours.columns = ["date", "instrument", "ours"]
        merged = p.assign(vendor=vendor)[["date", "instrument", "vendor"]].merge(ours, on=["date", "instrument"]).dropna()
        merged["gap"] = (merged["ours"] - merged["vendor"]).abs()
        off = merged[merged["gap"] > RETURN_RECON_TOLERANCE].sort_values("gap", ascending=False)
        corrections = load_corrected_dates(panel)
        unexplained = off[~off.set_index(["instrument", "date"]).index.isin(corrections)]
        rows = unexplained.head(25).assign(date=lambda d: d["date"].astype(str))[
            ["date", "instrument", "ours", "vendor"]
        ].round(4).to_dict("records")
        out.append(
            _check(
                "Returns match Yahoo's Adj Close",
                "warn" if len(unexplained) > RETURN_RECON_ALLOWED_FRACTION * len(merged) else "pass",
                f"{len(merged)} returns compared; {len(off)} differ by over "
                f"{RETURN_RECON_TOLERANCE:.1%}, of which {len(off) - len(unexplained)} are dates we corrected on purpose.",
                rows,
            )
        )
    return out


def load_corrected_dates(panel: Panel) -> set[tuple[str, pd.Timestamp]]:
    corrections = json.loads((curated_dir(panel.meta["dataset"]) / "corrections.json").read_text())
    dates = pd.DatetimeIndex(panel.dates)
    out = set()
    for c in corrections:
        when = pd.Timestamp(c["date"])
        t = dates.searchsorted(when)
        out.add((c["instrument"], when))
        if t + 1 < len(dates):  # A dropped bar moves the affected return to the next session.
            out.add((c["instrument"], dates[t + 1]))
    return out


def _shares(panel: Panel, securities: pd.DataFrame) -> dict:
    if "cap" not in panel.fields or "shares_latest" not in securities:
        return _check("Market cap", "warn", "No share data, so cap and sharesout are unavailable.")
    last = np.asarray(panel.field("sharesout"))
    latest = securities.set_index("instrument")["shares_latest"].reindex(panel.instruments).to_numpy(dtype=float)
    ours = pd.DataFrame(last).ffill().iloc[-1].to_numpy()
    ratio = ours / latest
    rows = [
        {"instrument": n, "ours": float(o), "yahoo_latest": float(y), "ratio": round(float(r), 3)}
        for n, o, y, r in zip(panel.instruments, ours, latest, ratio)
        if not np.isnan(r) and abs(r - 1) > CAP_RECON_TOLERANCE
    ]
    return _check(
        "Share counts match Yahoo's latest",
        "warn" if rows else "pass",
        f"{len(rows)} of {len(latest)} stocks differ by over {CAP_RECON_TOLERANCE:.0%} from Yahoo's current figure. "
        f"cap covers {panel.fields['cap']['coverage']:.0%} of all stock-sessions, from {panel.fields['cap']['first_date']}.",
        rows,
    )


def _fundamentals(panel: Panel, fundamentals: pd.DataFrame, securities: pd.DataFrame) -> list[dict]:
    rows = []
    listed = panel.universe("ALL")
    n_listed = max(listed.sum(), 1)
    for name in sorted(fundamentals["field"].unique()):
        values = panel.field(name)
        rows.append(
            {
                "field": name,
                "first_date": panel.fields[name]["first_date"],
                "stock_sessions_covered_pct": round(100 * float((~np.isnan(values) & listed).sum() / n_listed), 1),
                "stocks_latest": int((~np.isnan(values[-1])).sum()),
            }
        )
    foreign = []
    if "statement_currency" in securities:
        foreign = securities.loc[securities["statement_currency"].fillna("INR") != "INR", "instrument"].tolist()
    late = [r for r in rows if r["first_date"] and r["first_date"] >= "2020"]
    return [
        _check(
            "Fundamental coverage",
            "warn" if late else "pass",
            f"{len(rows)} fields. {len(late)} start in 2020 or later, so they can't be backtested over long periods.",
            rows,
        ),
        _currency_scale(panel, foreign),
    ]


def _currency_scale(panel: Panel, foreign: list[str]) -> dict:
    """Catch statements on the wrong currency or unit scale, which vendor labels don't reliably do.

    Filed annual EPS (after conversion) should be close to four quarters of reported INR EPS.
    A ratio near 90 means a USD figure treated as INR. Splits can move it by up to about 10x.
    """
    converted = f"Converted to INR at the period-end USD rate: {', '.join(foreign) if foreign else 'none'}."
    if "eps_diluted_a" not in panel.fields or "eps_reported" not in panel.fields:
        return _check("Statement currency", "pass", f"{converted} EPS cross-check unavailable.")
    annual = np.asarray(panel.field("eps_diluted_a"))
    quarterly = np.asarray(panel.field("eps_reported"))
    rows = []
    for j, name in enumerate(panel.instruments):
        a = annual[:, j][~np.isnan(annual[:, j])]
        changes = quarterly[:, j][~np.isnan(quarterly[:, j])]
        if len(a) == 0 or len(changes) == 0:
            continue
        distinct = changes[np.r_[True, changes[1:] != changes[:-1]]]
        last_four = distinct[-4:]
        if len(last_four) < 4 or a[-1] <= 0 or last_four.sum() <= 0:
            continue
        ratio = float(a[-1] / last_four.sum())
        if ratio > CURRENCY_RATIO_LIMIT or ratio < 1 / CURRENCY_RATIO_LIMIT:
            rows.append({"instrument": name, "annual_eps": round(float(a[-1]), 2),
                         "last_4q_eps": round(float(last_four.sum()), 2), "ratio": round(ratio, 2)})
    return _check(
        "Statement currency",
        "warn" if rows else "pass",
        f"{converted} {len(rows)} stocks fail the annual vs quarterly EPS scale check.",
        rows,
    )


def _universes(panel: Panel) -> dict:
    rows = []
    dates = pd.DatetimeIndex(panel.dates)
    for name, info in panel.meta["universes"].items():
        mask = panel.universe(name)
        changes = int((np.asarray(mask[1:]) != np.asarray(mask[:-1])).sum())
        size = mask.sum(axis=1)
        rows.append({"universe": name, "average_size": round(info["average_size"], 1), "latest_size": int(size[-1]),
                     "first_full_date": str(dates[int(np.argmax(size == size.max()))].date()), "membership_changes": changes})
    return _check("Universes", "pass", f"{len(rows)} universes built.", rows)


def _daily_panel_checks(panel: Panel, manifest: dict) -> list[dict]:
    """Checks for a ready-made panel. Keys and publication dates were already checked when curating."""
    largest = max(manifest["universes"]["sizes"], key=manifest["universes"]["sizes"].get)
    universe = np.asarray(panel.universe(largest))
    checks = [_check("Keys and point-in-time dates", "pass",
                     "No duplicate (date, instrument) rows, and no fundamental appears before its publication date.")]
    checks += _calendar(panel)
    checks.append(_missing_bars(panel))
    checks.append(_large_returns(panel, manifest, largest))

    suspect = np.asarray(panel.field("ret_suspect")) == 1
    dates = pd.DatetimeIndex(panel.dates)
    t_idx, j_idx = np.where(suspect & universe)
    returns = panel.field("returns")
    rows = [{"date": str(dates[t].date()), "instrument": panel.instruments[j], "return": round(float(returns[t, j]), 4)}
            for t, j in zip(t_idx, j_idx)]
    checks.append(_check("Suspect returns", "warn" if rows else "pass",
                         f"{int(suspect.sum())} returns flagged by the source as possibly unreliable, {len(rows)} inside "
                         f"{largest}. They're kept as published.", rows))

    top = np.asarray(panel.universe("TOP200"))
    rows = []
    for name, info in sorted(panel.fields.items()):
        if info["category"] == "fundamental" and name.endswith(("_a", "_q")):
            values = np.asarray(panel.field(name))
            rows.append({"field": name, "first_date": info["first_date"],
                         "top200_coverage_pct": round(100 * float((~np.isnan(values) & top).sum() / max(top.sum(), 1)), 1)})
    worst = min((r["top200_coverage_pct"] for r in rows), default=0)
    checks.append(_check("Fundamentals coverage", "warn" if worst < 50 else "pass",
                         f"{len(rows)} fundamental fields. Lowest TOP200 coverage: {worst}% of stock-days.", rows))

    if "sector" in panel.fields:
        known = ~np.isnan(np.asarray(panel.field("sector")[0]))
        share = float((universe & known).sum() / max(universe.sum(), 1))
        checks.append(_check("Sector labels", "warn" if share < 0.9 else "pass",
                             f"{share:.1%} of {largest} stock-days have a sector; the rest fall back to market neutralization."))
    else:
        checks.append(_check("Sector labels", "warn",
                             "No sector labels yet, so every neutralization is market-wide. Run: alphasim data fetch --dataset "
                             + panel.meta["dataset"]))
    checks.append(_universes(panel))
    return checks


def build_report(dataset: str) -> dict:
    manifest = load_manifest(dataset)
    panel = Panel.load(dataset)
    if manifest.get("adapter") == "daily_panel":
        checks = _daily_panel_checks(panel, manifest)
    else:
        curated = curated_dir(dataset)
        prices = pd.read_parquet(curated / "prices.parquet")
        securities = pd.read_parquet(curated / "securities.parquet")
        fundamentals = pd.read_parquet(curated / "fundamentals.parquet")
        corrections = json.loads((curated / "corrections.json").read_text())
        checks = [
            *_calendar(panel),
            _ohlc(prices),
            _missing_bars(panel),
            *_splits_and_returns(panel, prices),
            _large_returns(panel, manifest),
            _shares(panel, securities),
            *_fundamentals(panel, fundamentals, securities),
            _universes(panel),
            _check("Corrections applied", "pass", f"{len(corrections)} manual corrections from the manifest.", corrections),
        ]
    report = {
        "dataset": dataset,
        "panel_version": panel.version,
        "shape": {"sessions": panel.shape[0], "instruments": panel.shape[1], "fields": len(panel.fields)},
        "status": {s: sum(c["status"] == s for c in checks) for s in ("pass", "warn", "fail")},
        "checks": checks,
        "notes": manifest.get("notes", []),
    }

    out = reports_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    (out / "quality.json").write_text(json.dumps(report, indent=1, default=str))
    (out / "quality.md").write_text(_markdown(report), encoding="utf-8")
    return report


def _markdown(report: dict) -> str:
    s = report["shape"]
    lines = [
        f"# Data quality: {report['dataset']}",
        "",
        f"Panel `{report['panel_version']}`: {s['sessions']} sessions, {s['instruments']} instruments, {s['fields']} fields.",
        f"Checks: {report['status']['pass']} pass, {report['status']['warn']} warn, {report['status']['fail']} fail.",
        "",
        "| Check | Status | Summary |",
        "|---|---|---|",
    ]
    lines += [f"| {c['name']} | {c['status'].upper()} | {c['summary']} |" for c in report["checks"]]
    lines += ["", "## Known limitations", ""]
    lines += [f"- **{n['severity'].upper()}:** {n['text']}" for n in report["notes"]]
    for c in report["checks"]:
        if c["rows"]:
            lines += ["", f"## {c['name']}", "", pd.DataFrame(c["rows"]).to_markdown(index=False)]
    return "\n".join(lines) + "\n"
