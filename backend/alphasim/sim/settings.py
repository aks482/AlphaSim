"""Simulation settings. Exact semantics are in docs/SIMULATION_SEMANTICS.md."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CostSettings(BaseModel):
    """Equity delivery charges in basis points of traded value. One flat set of today's rates."""

    model_config = ConfigDict(extra="forbid")

    brokerage_bps: float = Field(0.0, ge=0)      # Discount brokers charge nothing on delivery.
    stt_bps: float = Field(10.0, ge=0)           # 0.1%, both sides.
    exchange_bps: float = Field(0.322, ge=0)     # NSE transaction charge, as shown by Zerodha.
    sebi_bps: float = Field(0.01, ge=0)          # Rs 10 per crore.
    stamp_buy_bps: float = Field(1.5, ge=0)      # 0.015%, buy side only.
    gst_fraction: float = Field(0.18, ge=0)      # On brokerage, exchange and SEBI charges.
    slippage_bps: float = Field(5.0, ge=0)       # Assumed execution slippage, not a statutory charge.
    hedge_bps: float = Field(4.0, ge=0)          # Index futures, each side: STT on sells, fees and slippage.

    @property
    def _common(self) -> float:
        taxed = self.brokerage_bps + self.exchange_bps + self.sebi_bps
        return taxed * (1 + self.gst_fraction) + self.stt_bps + self.slippage_bps

    @property
    def buy_rate(self) -> float:
        return (self._common + self.stamp_buy_bps) / 1e4

    @property
    def sell_rate(self) -> float:
        return self._common / 1e4


class SimSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str = "nse_master"
    region: Literal["IND"] = "IND"
    instrument_type: Literal["EQUITY"] = "EQUITY"
    universe: str = "TOP200"
    delay: Literal[0, 1] = 1
    neutralization: Literal[
        "none", "market", "sector", "industry", "subindustry",
        "slow", "fast", "slow_fast", "reversion_momentum", "crowding", "statistical",
    ] = "market"
    decay: int = Field(0, ge=0, le=512)
    truncation: float = Field(0.08, ge=0, le=1)
    pasteurize: bool = True
    nan_handling: bool = False
    unit_handling: Literal["verify", "off"] = "verify"
    max_trade: float = Field(0.0, ge=0, le=1)
    test_period_months: int = Field(24, ge=0, le=240)
    start: date = date(2010, 1, 1)
    end: date | None = None
    booksize: float = Field(200_000_000.0, gt=0)  # INR 20 crore gross: long plus short.
    short_mode: Literal["theoretical", "fno_only", "long_only"] = "theoretical"
    hedge: Literal["none", "index"] = "none"      # index: offset the book's net exposure with index futures.
    costs: CostSettings = Field(default_factory=CostSettings)

    @field_validator("end")
    @classmethod
    def _end_after_start(cls, value, info):
        if value is not None and "start" in info.data and value <= info.data["start"]:
            raise ValueError("end must be after start")
        return value


class CheckThresholds(BaseModel):
    """Pass/fail limits. Defaults were reported for US delay-1 alphas, so they're starting points."""

    model_config = ConfigDict(extra="forbid")

    min_sharpe: float = 1.25
    min_fitness: float = 1.0
    min_turnover: float = 0.01
    max_turnover: float = 0.70
    max_weight: float = 0.10
    sub_universe_factor: float = 0.75
    min_ladder_sharpe: float = 1.0
    min_history_years: float = 3.0
    min_net_sharpe: float = 0.0
    max_self_correlation: float = 0.7
