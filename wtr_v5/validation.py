from __future__ import annotations
from typing import Dict, Any
import pandas as pd


def _bool_counts(df: pd.DataFrame) -> Dict[str, int]:
    return {c: int(df[c].sum()) for c in df.columns if df[c].dtype == bool}


def build_hourly_validation(features_hour: pd.DataFrame, q_hour: pd.DataFrame, sig_hourly: pd.DataFrame) -> Dict[str, Any]:
    rep: Dict[str, Any] = {}

    # Overall counts of boolean signals
    rep['counts_true_hourly'] = _bool_counts(sig_hourly)

    # Yearly rates for main signals
    yr = sig_hourly.index.year
    main_cols = [c for c in ['blue', 'red', 'redA', 'redB', 'orange', 'yellow', 'pressure'] if c in sig_hourly.columns]
    by_year = {}
    for c in main_cols:
        by_year[c] = sig_hourly[c].groupby(yr).mean().to_dict()
    rep['rates_by_year'] = by_year

    # Event rates for hourly-base signals (e.g., blue_base_h, redA_h)
    event_cols = [c for c in ['blue_base_h', 'redA'] if c in sig_hourly.columns]
    event_by_year = {}
    for c in event_cols:
        event_by_year[c] = sig_hourly[c].groupby(yr).mean().to_dict()
    if event_by_year:
        rep['event_rates_by_year'] = event_by_year

    # Quantile exceed diagnostics at hourly level
    idx = features_hour.index.intersection(q_hour.index)
    feats = features_hour.loc[idx]
    qh = q_hour.loc[idx]
    mask = (~qh[['Q92_5_Sum_h', 'Q70_Mean_h']].isna().any(axis=1)) & (~feats[['Sum_hour', 'Mean_hour']].isna().any(axis=1))
    if mask.any():
        se1 = (feats['Sum_hour'] > qh['Q92_5_Sum_h']) & mask
        se2 = (feats['Mean_hour'] <= qh['Q70_Mean_h']) & mask
        both = se1 & se2
        denom = int(mask.sum()) or 1
        rep['quantile_exceed'] = {
            'hours_considered': int(mask.sum()),
            'sum>Q92.5(rate)': float(se1.sum() / denom),
            'mean<=Q70(rate)': float(se2.sum() / denom),
            'both(rate)': float(both.sum() / denom),
        }
    else:
        rep['quantile_exceed'] = {
            'hours_considered': 0,
            'sum>Q92.5(rate)': 0.0,
            'mean<=Q70(rate)': 0.0,
            'both(rate)': 0.0,
        }

    return rep
