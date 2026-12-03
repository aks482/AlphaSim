"""Command line entry point: alphasim <group> <command>."""

from __future__ import annotations

import argparse
import sys

DEFAULT_DATASET = "nse_master"


def _data_fetch(args: argparse.Namespace) -> None:
    from alphasim.data.curate import load_manifest
    from alphasim.data.yfinance_fetch import fetch

    manifest = load_manifest(args.dataset)
    if manifest.get("adapter") == "daily_panel":
        _fetch_labels(args.dataset, manifest)
        return
    spec = manifest.get("fetch", {})
    if spec.get("adapter") != "yfinance":
        sys.exit(f"{args.dataset}: no fetch adapter configured; place raw files in data/raw/{args.dataset}/ instead")
    fetch(args.dataset, manifest["instruments"], spec.get("suffix", ""), spec.get("fx"), args.fetch_id)


def _fetch_labels(dataset: str, manifest: dict) -> None:
    """For a ready-made panel the only thing to fetch is sector labels, for stocks that can
    enter the largest universe and are still trading (Yahoo doesn't know delisted symbols)."""
    import pandas as pd

    from alphasim.config import curated_dir, home
    from alphasim.data.curate import curate
    from alphasim.data.yfinance_fetch import fetch_labels

    if not manifest.get("groups", {}).get("file"):
        sys.exit(f"{dataset}: nothing to fetch")
    curate(dataset)
    securities = pd.read_parquet(curated_dir(dataset) / "securities.parquet")
    largest = max(manifest["universes"]["sizes"].values())
    recent = securities["last_date"] >= securities["last_date"].max() - pd.Timedelta(days=30)
    wanted = securities[(securities["best_rank"] <= largest) & recent]
    print(f"Fetching sector labels for {len(wanted)} stocks")
    frame = fetch_labels(dict(zip(wanted["instrument_id"], wanted["symbol"])), ".NS", home() / manifest["groups"]["file"])
    print(f"Done: {(frame['sector'] != '').sum()} of {len(frame)} have a sector")


def _data_build(args: argparse.Namespace) -> None:
    from alphasim.data.curate import curate
    from alphasim.data.panels import build_panels
    from alphasim.data.quality import build_report

    curate(args.dataset)
    path = build_panels(args.dataset, force=args.force)
    report = build_report(args.dataset)
    s = report["status"]
    print(f"Panel {path.name}: {report['shape']}")
    print(f"Quality: {s['pass']} pass, {s['warn']} warn, {s['fail']} fail")
    for check in report["checks"]:
        print(f"  [{check['status'].upper():4}] {check['name']}: {check['summary']}")


def _data_info(args: argparse.Namespace) -> None:
    from alphasim.data.panels import Panel

    panel = Panel.load(args.dataset)
    print(f"{panel.meta['dataset']} {panel.version}: {panel.shape[0]} sessions x {panel.shape[1]} instruments")
    print(f"Dates: {panel.dates[0]} to {panel.dates[-1]}")
    print("Universes:", {k: round(v["average_size"], 1) for k, v in panel.meta["universes"].items()})
    print(f"\n{'field':<28}{'category':<13}{'unit':<20}{'first':<12}{'coverage':>8}")
    for name, f in sorted(panel.fields.items(), key=lambda kv: (kv[1]["category"], kv[0])):
        print(f"{name:<28}{f['category']:<13}{f['unit']:<20}{str(f['first_date']):<12}{f['coverage']:>8.1%}")


def _feature_list(args: argparse.Namespace) -> None:
    from alphasim.features import load_source

    ws = load_source(args.dataset)
    for fid, spec in sorted(ws.specs.items()):
        state = ws.state(fid)
        print(f"{state['state']:<14}{fid:<36}{spec.category:<12}{spec.unit:<10}{spec.author:<6}{state['reason']}")
    for path, error in sorted(ws.spec_errors.items()):
        print(f"{'invalid spec':<14}{path:<36}{error}")
    if not ws.specs and not ws.spec_errors:
        print("No features yet. See docs/FEATURE_GUIDELINES.md")


def _feature_validate(args: argparse.Namespace) -> None:
    from alphasim.features import load_source, validate_all

    try:
        reports = validate_all(lambda: load_source(args.dataset), args.ids or None, force=args.force)
    except KeyError as exc:
        sys.exit(str(exc.args[0]))
    ws = load_source(args.dataset)
    for path, error in sorted(ws.spec_errors.items()):
        print(f"[FAIL] {path}: {error}")
    if not reports:
        print("Nothing to validate: every feature is already validated for its current definition. Use --force to re-run.")
    for report in reports:
        print(f"[{report['status'].upper()}] {report['id']}")
        for check in report["checks"]:
            if check["status"] != "pass" or args.verbose:
                print(f"    {check['status']:<5} {check['name']}: {check['detail']}")
    if ws.spec_errors or any(r["status"] != "pass" for r in reports):
        sys.exit(1)


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    print(f"Alpha Simulator on http://{args.host}:{args.port}")
    uvicorn.run("alphasim.api.app:app", host=args.host, port=args.port)


def _simulate(args: argparse.Namespace) -> None:
    from alphasim.expr import ExprErrors
    from alphasim.sim.run import simulate
    from alphasim.sim.settings import SimSettings

    from alphasim.data.panels import Panel

    defaults = dict(Panel.load(args.dataset).meta.get("defaults", {}))
    if args.universe:
        defaults["universe"] = args.universe
    settings = SimSettings(dataset=args.dataset, delay=args.delay, neutralization=args.neutralization, decay=args.decay,
                           **defaults)
    try:
        result = simulate(args.expression, settings)
    except ExprErrors as exc:
        for error in exc.errors:
            print(f"Error at {error.start}-{error.end}: {error.message}")
        sys.exit(1)
    print(f"Run {result['run_id']}")
    for name in ("in_sample", "test"):
        for basis in ("gross", "net"):
            m = result["summary"][name][basis]
            print(f"{name:>10} {basis:<6} sharpe {m['sharpe']:6.2f}  returns {m['returns']:7.1%}  turnover {m['turnover']:6.1%}"
                  f"  fitness {m['fitness']:6.2f}  drawdown {m['drawdown']:6.1%}  margin {m['margin_bps']:6.1f}bps")
    for check in result["checks"]:
        print(f"  [{check['status'].upper():7}] {check['name']}: {check['value'] if check['value'] is None else round(check['value'], 3)} (limit {check['limit']})")
    for warning in result["warnings"]:
        print(f"  Warning: {warning}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="alphasim")
    groups = parser.add_subparsers(dest="group", required=True)
    data = groups.add_parser("data", help="Fetch and build datasets").add_subparsers(dest="command", required=True)

    serve = groups.add_parser("serve", help="Start the API and UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8710)
    serve.set_defaults(fn=_serve)

    sim = groups.add_parser("simulate", help="Simulate one expression and print its metrics")
    sim.add_argument("expression")
    sim.add_argument("--dataset", default=DEFAULT_DATASET)
    sim.add_argument("--universe", help="Default: the dataset's default universe")
    sim.add_argument("--delay", type=int, default=1, choices=[0, 1])
    sim.add_argument("--neutralization", default="market")
    sim.add_argument("--decay", type=int, default=0)
    sim.set_defaults(fn=_simulate)

    def command(name: str, fn, help_text: str) -> argparse.ArgumentParser:
        p = data.add_parser(name, help=help_text)
        p.add_argument("--dataset", default=DEFAULT_DATASET)
        p.set_defaults(fn=fn)
        return p

    command("fetch", _data_fetch, "Download a new raw snapshot").add_argument(
        "--fetch-id", help="Snapshot name (default: today). Reuse a name to resume it."
    )
    command("build", _data_build, "Curate raw data, build panels and the quality report").add_argument(
        "--force", action="store_true", help="Rebuild panels even if this version exists"
    )
    command("info", _data_info, "List fields and universes in the current panel")

    parity = groups.add_parser("parity", help="Regenerate docs/PARITY.md from the operator registry")
    parity.set_defaults(fn=lambda args: print(f"Wrote {__import__('alphasim.parity', fromlist=['write']).write()}"))

    feature = groups.add_parser("feature", help="List and validate features").add_subparsers(dest="command", required=True)
    listing = feature.add_parser("list", help="Every feature spec and its state on a dataset")
    listing.add_argument("--dataset", default=DEFAULT_DATASET)
    listing.set_defaults(fn=_feature_list)
    check = feature.add_parser("validate", help="Validate feature specs; exits 1 if any fails")
    check.add_argument("ids", nargs="*", help="Feature ids (default: all not yet validated)")
    check.add_argument("--dataset", default=DEFAULT_DATASET)
    check.add_argument("--force", action="store_true", help="Re-validate features that already passed or failed")
    check.add_argument("--verbose", "-v", action="store_true", help="Show passing checks too")
    check.set_defaults(fn=_feature_validate)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
