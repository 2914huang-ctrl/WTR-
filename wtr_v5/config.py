from __future__ import annotations
from dataclasses import asdict
from typing import Any
import yaml
from .params import ParamSet, Windows, Thresholds, Frequency, ShockConfig


def load_params_from_yaml(path: str) -> ParamSet:
    with open(path, 'r', encoding='utf-8') as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    asset = cfg.get('asset', 'BTC')
    param_version = cfg.get('param_version', '1.0.0')

    w_cfg = cfg.get('windows', {}) or {}
    windows = Windows(
        quantile_days=int(w_cfg.get('quantile_days', 155)),
        min_periods=int(w_cfg.get('min_periods', 60)),
        risk_zone_count_window_days=int(w_cfg.get('risk_zone_count_window_days', 7)),
    )

    t_cfg = cfg.get('thresholds', {}) or {}
    thresholds = Thresholds(
        q_sum_blue=float(t_cfg.get('q_sum_blue', 0.925)),
        q_mean_blue=float(t_cfg.get('q_mean_blue', 0.70)),
        q_sum_redA=float(t_cfg.get('q_sum_redA', 0.95)),
        q_mean_redA=float(t_cfg.get('q_mean_redA', 0.68)),
        q_sum_shock=float(t_cfg.get('q_sum_shock', 0.90)),
        q_mean_shock=float(t_cfg.get('q_mean_shock', 0.75)),
        shock_multiplier=float(t_cfg.get('shock_multiplier', 1.2)),
        q_sum_pressure=float(t_cfg.get('q_sum_pressure', 0.99)),
        q_mean_pressure=float(t_cfg.get('q_mean_pressure', 0.985)),
        q_sum_event=float(t_cfg.get('q_sum_event', 0.95)),
        q_count7_sensitivity=float(t_cfg.get('q_count7_sensitivity', 0.95)),
    )

    f_cfg = cfg.get('freq', {}) or {}
    freq = Frequency(
        count14=int(f_cfg.get('count14', 3)),
        count30=int(f_cfg.get('count30', 4)),
    )

    s_cfg = cfg.get('shock', {}) or {}
    shock = ShockConfig(
        multiplier=(float(s_cfg['multiplier']) if s_cfg.get('multiplier') is not None else None),
        sum_quantile_include_current=s_cfg.get('sum_quantile_include_current'),
        mean_quantile_include_current=s_cfg.get('mean_quantile_include_current'),
        q_sum=(float(s_cfg['q_sum']) if s_cfg.get('q_sum') is not None else None),
        q_mean=(float(s_cfg['q_mean']) if s_cfg.get('q_mean') is not None else None),
        interpolation=s_cfg.get('interpolation'),
    )

    # Optional flags (top-level)
    signal_mode = cfg.get('signal_mode', 'daily_map')
    quantiles_include_current = bool(cfg.get('quantiles_include_current', True))
    daily_mean_mode = cfg.get('daily_mean_mode', 'unweighted')
    hourly_mean_mode = cfg.get('hourly_mean_mode', 'weighted')

    return ParamSet(
        asset=asset,
        param_version=param_version,
        windows=windows,
        thresholds=thresholds,
        freq=freq,
        shock=shock,
        signal_mode=signal_mode,
        quantiles_include_current=quantiles_include_current,
        daily_mean_mode=daily_mean_mode,
        hourly_mean_mode=hourly_mean_mode,
    )


def dump_params_to_yaml(params: ParamSet) -> str:
    d: dict[str, Any] = {
        'asset': params.asset,
        'param_version': params.param_version,
        'windows': asdict(params.windows),
        'thresholds': asdict(params.thresholds),
        'freq': asdict(params.freq),
        'signal_mode': params.signal_mode,
        'quantiles_include_current': params.quantiles_include_current,
        'daily_mean_mode': params.daily_mean_mode,
        'hourly_mean_mode': params.hourly_mean_mode,
    }
    shock_dict = {
        'multiplier': params.shock.multiplier,
        'sum_quantile_include_current': params.shock.sum_quantile_include_current,
        'mean_quantile_include_current': params.shock.mean_quantile_include_current,
        'q_sum': params.shock.q_sum,
        'q_mean': params.shock.q_mean,
        'interpolation': params.shock.interpolation,
    }
    shock_dict = {k: v for k, v in shock_dict.items() if v is not None}
    if shock_dict:
        d['shock'] = shock_dict
    return yaml.safe_dump(d, sort_keys=False, allow_unicode=True)
