# Alpha Simulator

BRAIN-style alpha research for NSE equities. Backend in `backend/` (Python, run commands from there
with `.venv\Scripts\...`), UI in `frontend/` (React + Vite).

- **Adding a feature:** follow `docs/FEATURE_GUIDELINES.md` exactly, then run
  `alphasim feature validate <id> -v` and fix every failure. Never add a feature without validating it.
- **Adding a dataset:** `docs/DATA_FORMAT.md`.
- **How simulation works:** `docs/SIMULATION_SEMANTICS.md`. Change it whenever behavior changes.
- **Tests:** `.venv\Scripts\python -m pytest` in `backend/`. Every operator, feature path and
  simulator rule has a look-ahead or known-answer test; keep it that way.
- Saved alphas are JSON files in `alphas/`, written by the app. Their cached PnL lives in `data/library/`.
- Raw data in `data/` is never modified. Don't commit unless asked.
