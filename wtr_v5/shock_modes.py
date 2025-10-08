from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Dict, Any

import numpy as np
import pandas as pd

from .params import ParamSet
from .quantiles import safe_rolling_quantile


@dataclass(frozen=True)
class ShockVariant:
    mode: str
    multiplier: float | None = None
    q_sum: float | None = None
    q_mean: float | None = None
    sum_include_current: bool | None = None
    mean_include_current: bool | None = None
    interpolation: str | None = None


def _resolve_variant(params: ParamSet, variant: ShockVariant) -> Dict[str, Any]:
    base_defaults = variant_from_params(params, mode=variant.mode)
    resolved = {
        'mode': variant.mode,
        'multiplier': float(variant.multiplier if variant.multiplier is not None else base_defaults.multiplier),
        'q_sum': float(variant.q_sum if variant.q_sum is not None else base_defaults.q_sum),
        'q_mean': float(variant.q_mean if variant.q_mean is not None else base_defaults.q_mean),
        'sum_include_current': bool(variant.sum_include_current if variant.sum_include_current is not None else base_defaults.sum_include_current),
        'mean_include_current': bool(variant.mean_include_current if variant.mean_include_current is not None else base_defaults.mean_include_current),
        'interpolation': (variant.interpolation or base_defaults.interpolation or 'linear'),
    }
    return resolved


def _compute_quantile(series: pd.Series, q: float, params: ParamSet, include_current: bool, interpolation: str) -> pd.Series:
    q_series = safe_rolling_quantile(series, q, params.windows, interpolation=interpolation)
    if not include_current:
        q_series = q_series.shift(1)
    return q_series


def build_variant_frame(hourly: pd.DataFrame, params: ParamSet, variant: ShockVariant) -> pd.DataFrame:
    res = _resolve_variant(params, variant)
    sum_h = pd.to_numeric(hourly['Sum_hour'], errors='coerce')
    mean_h = pd.to_numeric(hourly['Mean_hour'], errors='coerce')
    q_sum = _compute_quantile(sum_h, res['q_sum'], params, res['sum_include_current'], res['interpolation'])
    q_mean = _compute_quantile(mean_h, res['q_mean'], params, res['mean_include_current'], res['interpolation'])
    q_mult = q_sum * res['multiplier']
    mask_sum = sum_h > q_sum
    mask_mean = mean_h <= q_mean
    mask_mult = sum_h > q_mult
    shock_h = (mask_sum & mask_mean & mask_mult).fillna(False)
    frame = pd.DataFrame({
        'mode': res['mode'],
        'sum_h': sum_h,
        'mean_h': mean_h,
        'q_sum': q_sum,
        'q_sum_mult': q_mult,
        'q_mean': q_mean,
        'sum_gt_q': mask_sum,
        'mean_le_q': mask_mean,
        'sum_gt_q_mult': mask_mult,
        'shock_h': shock_h,
        'multiplier': res['multiplier'],
    }, index=hourly.index)
    return frame


def _iter_clusters(shock_mask: pd.Series) -> Iterable[pd.DatetimeIndex]:
    mask = shock_mask.fillna(False)
    if mask.empty:
        return []
    groups = mask.ne(mask.shift()).cumsum()
    spans: List[pd.DatetimeIndex] = []
    for _, g in mask[mask].groupby(groups):
        spans.append(g.index)
    return spans


def build_lead_table(frame: pd.DataFrame) -> pd.DataFrame:
    shock = frame['shock_h'].fillna(False)
    sum_h = frame['sum_h']
    rows: List[Dict[str, Any]] = []
    for cid, idx in enumerate(_iter_clusters(shock), start=1):
        if len(idx) == 0:
            continue
        cluster_sum = sum_h.reindex(idx)
        if cluster_sum.empty:
            continue
        peak_ts = cluster_sum.idxmax()
        orange_ts = idx[0]
        peak_sum = cluster_sum.loc[peak_ts]
        orange_sum = cluster_sum.loc[orange_ts]
        orange_mean = frame['mean_h'].reindex([orange_ts]).iloc[0]
        orange_q_sum = frame['q_sum'].reindex([orange_ts]).iloc[0]
        orange_q_mean = frame['q_mean'].reindex([orange_ts]).iloc[0]
        peak_mean = frame['mean_h'].reindex([peak_ts]).iloc[0]
        lead_hours = (orange_ts - peak_ts) / np.timedelta64(1, 'h')
        rows.append({
            'mode': frame['mode'].iloc[0],
            'cluster_id': cid,
            'cluster_start_utc': idx[0],
            'cluster_end_utc': idx[-1],
            'hours_in_cluster': len(idx),
            'orange_ts_utc': orange_ts,
            'peak_ts_utc': peak_ts,
            'lead_hours': float(lead_hours),
            'sum_at_orange': float(orange_sum),
            'mean_at_orange': float(orange_mean) if pd.notna(orange_mean) else np.nan,
            'q_sum_at_orange': float(orange_q_sum) if pd.notna(orange_q_sum) else np.nan,
            'q_mean_at_orange': float(orange_q_mean) if pd.notna(orange_q_mean) else np.nan,
            'sum_at_peak': float(peak_sum) if pd.notna(peak_sum) else np.nan,
            'mean_at_peak': float(peak_mean) if pd.notna(peak_mean) else np.nan,
            'orange_day_utc': orange_ts.normalize(),
        })
    return pd.DataFrame(rows)


def build_gate_metrics(frame: pd.DataFrame, leads: pd.DataFrame) -> Dict[str, Any]:
    mode = frame['mode'].iloc[0]
    metrics: Dict[str, Any] = {'mode': mode}
    metrics['hours_total'] = int(frame['sum_h'].notna().sum())
    for col, out_name in [('sum_gt_q', 'rate_sum_gt_q'), ('mean_le_q', 'rate_mean_le_q'), ('sum_gt_q_mult', 'rate_sum_gt_q_mult'), ('shock_h', 'rate_conjunction')]:
        series = frame[col]
        metrics[out_name] = float(series.mean(skipna=True))
    metrics['shock_hours'] = int(frame['shock_h'].sum())
    if isinstance(frame.index, pd.DatetimeIndex) and not frame.index.empty:
        daily = frame['shock_h'].resample('1D').max()
        metrics['shock_days'] = int(daily.sum())
    else:
        metrics['shock_days'] = 0
    if leads.empty:
        metrics['lead_median'] = float('nan')
        metrics['lead_mean'] = float('nan')
        metrics['lead_p25'] = float('nan')
        metrics['lead_p75'] = float('nan')
    else:
        lh = leads['lead_hours'].dropna()
        if lh.empty:
            metrics['lead_median'] = float('nan')
            metrics['lead_mean'] = float('nan')
            metrics['lead_p25'] = float('nan')
            metrics['lead_p75'] = float('nan')
        else:
            metrics['lead_median'] = float(lh.median())
            metrics['lead_mean'] = float(lh.mean())
            metrics['lead_p25'] = float(lh.quantile(0.25))
            metrics['lead_p75'] = float(lh.quantile(0.75))
    return metrics


def variant_from_params(params: ParamSet, mode: str = 'runtime') -> ShockVariant:
    shock_cfg = getattr(params, 'shock', None)
    multiplier = shock_cfg.multiplier if (shock_cfg and shock_cfg.multiplier is not None) else params.thresholds.shock_multiplier
    q_sum = shock_cfg.q_sum if (shock_cfg and shock_cfg.q_sum is not None) else params.thresholds.q_sum_shock
    q_mean = shock_cfg.q_mean if (shock_cfg and shock_cfg.q_mean is not None) else params.thresholds.q_mean_shock
    sum_inc = shock_cfg.sum_quantile_include_current if (shock_cfg and shock_cfg.sum_quantile_include_current is not None) else params.quantiles_include_current
    mean_inc = shock_cfg.mean_quantile_include_current if (shock_cfg and shock_cfg.mean_quantile_include_current is not None) else params.quantiles_include_current
    interpolation = shock_cfg.interpolation if (shock_cfg and shock_cfg.interpolation) else 'linear'
    return ShockVariant(
        mode=mode,
        multiplier=float(multiplier),
        q_sum=float(q_sum),
        q_mean=float(q_mean),
        sum_include_current=bool(sum_inc),
        mean_include_current=bool(mean_inc),
        interpolation=interpolation,
    )

def evaluate_variants(hourly: pd.DataFrame, params: ParamSet, variants: Iterable[ShockVariant]) -> Dict[str, Any]:
    threshold_frames: List[pd.DataFrame] = []
    lead_frames: List[pd.DataFrame] = []
    gate_rows: List[Dict[str, Any]] = []
    for variant in variants:
        frame = build_variant_frame(hourly, params, variant)
        threshold_frames.append(frame)
        leads = build_lead_table(frame)
        if not leads.empty:
            lead_frames.append(leads)
        gate_rows.append(build_gate_metrics(frame, leads))
    if threshold_frames:
        threshold_track = pd.concat(threshold_frames).reset_index().rename(columns={'index': 'timestamp_utc'})
    else:
        threshold_track = pd.DataFrame(columns=['timestamp_utc'])
    if lead_frames:
        lead_table = pd.concat(lead_frames).sort_values(['mode', 'orange_ts_utc'])
    else:
        lead_table = pd.DataFrame(columns=['mode'])
    gate_rates = pd.DataFrame(gate_rows)
    return {
        'threshold_track': threshold_track,
        'lead_table': lead_table,
        'gate_rates': gate_rates,
    }
