# Alpha Simulator

Expression-based alpha research for Indian equities, in the style of WorldQuant BRAIN: write an expression,
simulate it, and get metrics, checks, plots and a full trade ledger.

Status: data layer, expression engine with all listed BRAIN operators, single-alpha simulator with group and risk-factor
neutralization, the feature layer, the alpha library, batches and the data explorer are built (milestones M0–M5). Portfolio
backtests and optimizers are next. [PARITY.md](docs/PARITY.md) lists what matches BRAIN and what differs.

## The app

| Page | What it's for |
|---|---|
| Simulate | Write an expression, set universe, delay, neutralization, costs, shorting and hedging, and see metrics, checks, plots and every trade |
| Alphas | Saved alphas (files in `alphas/`): sort, filter, compare correlations, and see what a selection earns together |
| Sweep | Run one alpha across parameter values: put `{name}` in the expression and give each a set (`3, 5, 10`), a linear range (`5:50:5`, `lin(5, 50, 10)`) or a non-linear one (`log(5, 250, 6)`). Every combination runs, with a report by parameter and a CSV |
| Features | Build and validate new fields |
| Data | Every field's coverage, distribution and sample series, and the operator reference |

## Features

Features are new fields built from existing ones, in `features/<category>/<id>.yaml`. They're used by name in
any expression once validated, which includes a look-ahead test. Create them on the app's Features page, or as
files following [docs/FEATURE_GUIDELINES.md](docs/FEATURE_GUIDELINES.md) (written so an LLM can follow it), then:

```powershell
.venv\Scripts\alphasim feature validate -v     # validates new or changed specs
.venv\Scripts\alphasim feature list
```

## Data

| Dataset | What it is | Use it for |
|---|---|---|
| `nse_master` (default) | Every NSE main-board stock, 2020-01 to 2026-07, from `data/NSE_master_v1_complete.zip`. Includes delisted stocks, F&O membership and bans, delivery data, point-in-time fundamentals for about 200 companies | Research |
| `yfinance_nse` | About 50 of today's large caps from Yahoo, 2005 onwards | Longer history, with survivorship bias |

## Run it

Requires Python 3.11+ and Node 18+, and about 12 GB of free disk for the built data.

The repo includes the raw inputs in `data/raw/` (sector labels and Yahoo prices) and the column guide. The NSE
master dataset is too big for git, so download it from the
[data-v1 release](https://github.com/aks482/AlphaSim/releases/tag/data-v1) into `data/` first (832 MB):

```powershell
Invoke-WebRequest https://github.com/aks482/AlphaSim/releases/download/data-v1/NSE_master_v1_complete.zip -OutFile data\NSE_master_v1_complete.zip
(Get-FileHash data\NSE_master_v1_complete.zip).Hash   # should be D8EEA1277F873A5F502BAC943CDBBA612E2CEF43400961D9DCD17E3E1FF71378
```

Then build the panels. This takes a while the first time.

```powershell
cd backend
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\alphasim data build                          # curate, build panels and the data-quality report
.venv\Scripts\alphasim data build --dataset yfinance_nse   # optional second dataset
# To refresh the raw inputs from Yahoo instead of using the committed ones:
#   .venv\Scripts\alphasim data fetch  /  .venv\Scripts\alphasim data fetch --dataset yfinance_nse

cd ..\frontend
npm install
npm run build

cd ..\backend
.venv\Scripts\alphasim serve          # open http://127.0.0.1:8710
```

For UI development, run `npm run dev` in `frontend/` (http://localhost:5180), which proxies the API.

From the command line: `alphasim simulate "rank(-returns)" --universe TOP500`.

## Tests

```powershell
cd backend
.venv\Scripts\python -m pytest
```

## Docs

- [Simulation semantics](docs/SIMULATION_SEMANTICS.md): exactly how an alpha becomes trades and PnL.
- [Adding a dataset](docs/DATA_FORMAT.md): manifests, cleaning rules and corrections.
- `data/reports/<dataset>/quality.md`: what's wrong with each dataset.

## Read before trusting a result

`nse_master` has no survivorship bias but only about 6.5 years of history, and fundamentals cover about
200 companies. Sector labels are today's, applied to all history. `yfinance_nse` has survivorship bias:
compare alphas with each other there rather than trusting absolute returns.
