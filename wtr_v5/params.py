from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Windows:
    quantile_days: int = 155
    min_periods: int = 60
    risk_zone_count_window_days: int = 7


@dataclass(frozen=True)
class Thresholds:
    # Blue / RedA / Shockwave / Pressure
    q_sum_blue: float = 0.925
    q_mean_blue: float = 0.70
    q_sum_redA: float = 0.95
    q_mean_redA: float = 0.68
    q_sum_shock: float = 0.90
    q_mean_shock: float = 0.75
    shock_multiplier: float = 1.2
    q_sum_pressure: float = 0.99
    q_mean_pressure: float = 0.985

    # Risk Zone (yellow)
    q_sum_event: float = 0.95
    q_count7_sensitivity: float = 0.95


@dataclass(frozen=True)
class Frequency:
    count14: int = 3
    count30: int = 4


@dataclass(frozen=True)
class ShockConfig:
    multiplier: float | None = None
    sum_quantile_include_current: bool | None = None
    mean_quantile_include_current: bool | None = None
    q_sum: float | None = None
    q_mean: float | None = None
    interpolation: str | None = None


@dataclass(frozen=True)
class ParamSet:
    asset: str = "BTC"
    param_version: str = "1.0.0"
    windows: Windows = Windows()
    thresholds: Thresholds = Thresholds()
    freq: Frequency = Frequency()
    shock: ShockConfig = ShockConfig()
    # Execution/semantic flags
    signal_mode: str = "daily_map"  # one of: daily_map, hour_native
    quantiles_include_current: bool = True  # if False, quantiles are shifted by 1 period
    daily_mean_mode: str = "unweighted"  # one of: unweighted, weighted
    hourly_mean_mode: str = "weighted"   # one of: weighted, unweighted (default±£³ÖÏÖ×´)
