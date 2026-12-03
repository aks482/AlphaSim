"""Project paths. Set ALPHASIM_HOME to relocate the datasets/ and data/ folders."""

from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    env = os.environ.get("ALPHASIM_HOME")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def datasets_dir() -> Path:
    return home() / "datasets"


def data_dir() -> Path:
    return home() / "data"


def raw_dir(dataset: str) -> Path:
    return data_dir() / "raw" / dataset


def curated_dir(dataset: str) -> Path:
    return data_dir() / "curated" / dataset


def panels_dir(dataset: str) -> Path:
    return data_dir() / "panels" / dataset


def reports_dir(dataset: str) -> Path:
    return data_dir() / "reports" / dataset
