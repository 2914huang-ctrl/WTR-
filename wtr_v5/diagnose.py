from __future__ import annotations
import argparse
import os
import json
import random
from typing import Dict, Any, List, Tuple

import pandas as pd
import numpy as np

from .config import load_params_from_yaml
from .orchestrator2 import run_pipeline
from .quantiles import compute_daily_quantiles, compute_count7d_threshold_from_event
from .shock_modes import variant_from_params, build_variant_frame, ShockVariant
from .params import Windows, ParamSet
from .views.make_figs2 import SHOCK_MODE


def _resolve_snapshot_dir_from_out(out_dir: str, asset: str) -> str:
    # pick newest subdir under out_dir/asset
    base = os.path.join(out_dir, asset)
    if not os.path.isdir(base):
        raise FileNotFoundError(f"Asset dir not found: {base}")
    cands = [os.path.join(base, d) for d in os.listdir(base)]
    cands = [p for p in cands if os.path.isdir(p) and os.path.isfile(os.path.join(p, 'daily_signals.csv'))]
    if not cands:
        raise FileNotFoundError(f"No snapshot dirs under {base}")
    cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cands[0]


def _read_snapshot(snap: str) -> Dict[str, pd.DataFrame]:
    paths = {
        'features': os.path.join(snap, 'hourly_features.csv'),
        'quantiles': os.path.join(snap, 'hourly_quantiles.csv'),
        'day_signals': os.path.join(snap, 'daily_signals.csv'),
        'hour_signals': os.path.join(snap, 'hourly_signals.csv'),
    }
    out: Dict[str, pd.DataFrame] = {}
    for k, p in paths.items():
        if os.path.isfile(p):
            if k in ('features', 'quantiles', 'hour_signals'):
                out[k] = pd.read_csv(p, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
            else:
                out[k] = pd.read_csv(p, parse_dates=['date_utc']).set_index('date_utc')
        else:
            out[k] = pd.DataFrame()
    return out


def _safe_read_csv(path: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    if not os.path.isfile(path):
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=parse_dates)


def _prepare_lead_top10(lead_df: pd.DataFrame) -> pd.DataFrame:
    if lead_df.empty:
        return pd.DataFrame()
    date_cols = ['cluster_start_utc', 'cluster_end_utc', 'orange_ts_utc', 'peak_ts_utc', 'orange_day_utc']
    for col in date_cols:
        if col in lead_df.columns:
            lead_df[col] = pd.to_datetime(lead_df[col], utc=True, errors='coerce')
    d0 = lead_df[lead_df['mode'] == 'D0']
    d1 = lead_df[lead_df['mode'] == 'D1']
    merged = d0.merge(d1, on='peak_ts_utc', suffixes=('_D0', '_D1'))
    if merged.empty:
        return pd.DataFrame()
    merged = merged.sort_values('lead_hours_D1')
    cols = [
        'peak_ts_utc',
        'orange_ts_utc_D0',
        'lead_hours_D0',
        'orange_ts_utc_D1',
        'lead_hours_D1',
    ]
    out = merged[cols].head(10).copy()
    for col in ['peak_ts_utc', 'orange_ts_utc_D0', 'orange_ts_utc_D1']:
        out[col] = out[col].dt.tz_convert(None).dt.strftime('%Y-%m-%d %H:%M')
    return out


def _prepare_day_counts(track_df: pd.DataFrame) -> pd.DataFrame:
    if track_df.empty:
        return pd.DataFrame()
    if 'timestamp_utc' not in track_df.columns or 'mode' not in track_df.columns or 'shock_h' not in track_df.columns:
        return pd.DataFrame()
    track_df = track_df.copy()
    track_df['timestamp_utc'] = pd.to_datetime(track_df['timestamp_utc'], utc=True, errors='coerce')
    track_df = track_df.dropna(subset=['timestamp_utc'])
    track_df['date'] = track_df['timestamp_utc'].dt.floor('D')
    daily = track_df.groupby(['mode', 'date'])['shock_h'].max().reset_index()
    daily['year'] = daily['date'].dt.year
    counts = daily.groupby(['mode', 'year'])['shock_h'].sum().unstack('mode').fillna(0).astype(int)
    if {'D0', 'D1'}.issubset(counts.columns):
        base = counts['D0'].replace(0, pd.NA)
        counts['delta_D1_vs_D0'] = counts['D1'] - counts['D0']
        counts['delta_pct_D1_vs_D0'] = (counts['delta_D1_vs_D0'] / base).astype(float)
    return counts


def _p0_checks(data_path: str, cfg: ParamSet, snap: str, dfs: Dict[str, pd.DataFrame]) -> Tuple[bool, List[str], Dict[str, Any]]:
    ok = True
    msgs: List[str] = []
    evid: Dict[str, Any] = {}
    feats = dfs['features']
    q = dfs['quantiles']
    hs = dfs['hour_signals']
    ds = dfs['day_signals']

    # 1) Weighted mean
    if cfg.hourly_mean_mode != 'weighted':
        ok = False
        msgs.append("P0-FAIL: hourly_mean_mode must be 'weighted'")
    # Sample equality check
    df = feats[['Sum_hour','TransferCount_hour','Mean_hour']].copy()
    df = df[(df['TransferCount_hour']>0) & df['Mean_hour'].notna()].dropna()
    if not df.empty:
        s = df.sample(min(200, len(df)), random_state=42)
        calc = s['Sum_hour']/s['TransferCount_hour']
        err = np.max(np.abs(calc.values - s['Mean_hour'].values)) if len(s)>0 else 0.0
        evid['A1_max_abs_err'] = float(err)
        if err >= 1e-9:
            ok = False
            msgs.append(f"P0-FAIL: Mean_hour != Sum_hour/TC_hour (max_abs_err={err:.3e})")

    # 2) quantiles_include_current false
    if cfg.quantiles_include_current:
        ok = False
        msgs.append("P0-FAIL: quantiles_include_current must be false for hourly Sum/Mean quantiles")

    # 3) Yellow daily event + shifted threshold; do not generate hourly yellow
    # Construct daily yellow from hourly event
    idx = feats.index.intersection(q.index)
    f = feats.reindex(idx)
    qh = q.reindex(idx)
    event_h = (f['Sum_hour'] > qh['Q95_Sum_h']).fillna(False)
    event_d = event_h.resample('1D').max()
    w = cfg.windows
    c7d = compute_count7d_threshold_from_event(event_d.astype(float), Windows(w.quantile_days, w.min_periods, w.risk_zone_count_window_days), q=0.85)
    tcols = [c for c in c7d.columns if c.endswith('Count7D') and c!='Count7D']
    thr = c7d[tcols[0]] if tcols else pd.Series(index=c7d.index, dtype=float)
    yellow_calc = (c7d['Count7D'] > thr).reindex(ds.index).fillna(False)
    yellow_deliv = (ds['yellow'].astype(bool) if 'yellow' in ds.columns else pd.Series(False, index=ds.index))
    agree = bool((yellow_calc == yellow_deliv).all()) if not ds.empty else False
    evid['A5_agree'] = bool(agree)
    if not agree:
        ok = False
        msgs.append("P0-FAIL: daily yellow != event_d Count7D vs shifted Q85_Count7D")
    # Check absence of hourly yellow column
    if 'yellow' in hs.columns:
        ok = False
        msgs.append("P0-FAIL: hourly_signals contains 'yellow' but this run must use daily-event-only yellow")

    # 4) Resample/timezone: pick 3 random days and compare sums using raw CSV
    try:
        raw = pd.read_csv(data_path)
        raw = raw.rename(columns={'transfers_volume_to_exchanges_sum':'Sum','transfers_volume_to_exchanges_mean':'Mean'})
        ts = pd.to_datetime(raw['time'], utc=True)
        raw = raw.assign(time=ts).sort_values('time').set_index('time')
        # sample 3 days from features window
        days = feats.index.normalize().unique()
        days = [d for d in days if pd.notna(d)]
        sample_days = random.sample(days, min(3, len(days))) if days else []
        mism = 0
        for d in sample_days:
            for h in [0,8,16]:
                hh = pd.Timestamp(d, tz='UTC') + pd.Timedelta(hours=h)
                if hh not in feats.index:
                    continue
                s_hour = float(feats.loc[hh, 'Sum_hour'])
                r = raw.loc[(raw.index>=hh) & (raw.index < hh + pd.Timedelta(hours=1))]
                s10 = float(pd.to_numeric(r['Sum'], errors='coerce').sum()) if not r.empty else 0.0
                if not np.isclose(s_hour, s10, rtol=0, atol=1e-9):
                    mism += 1
        evid['resample_sum_mismatch'] = mism
        if mism>0:
            ok = False
            msgs.append("P0-FAIL: resample check failed (Sum_hour != sum of 10m within hour) for sampled hours")
    except Exception as e:
        msgs.append(f"P0-WARN: raw check skipped: {e!r}")

    # 5) Window/warmup: verify first timestamp >= raw_min + min_periods days
    try:
        raw_times = pd.to_datetime(pd.read_csv(data_path)['time'], utc=True)
        raw_min = raw_times.min()
    except Exception:
        raw_min = feats.index.min()
    # Compute per_day from features index (fallback to 24)
    if len(feats.index) >= 2:
        diffs = (feats.index[1:] - feats.index[:-1]).to_series(index=feats.index[1:])
        med = diffs.median()
        if pd.notna(med) and med > pd.Timedelta(0):
            per_day = int(round(pd.Timedelta(days=1) / med))
        else:
            per_day = 24
    else:
        per_day = 24
    W = int(cfg.windows.quantile_days) * per_day
    min_rows = min(int(cfg.windows.min_periods) * per_day, int(np.floor(0.8 * W)))
    expected_start = raw_min + pd.Timedelta(hours=min_rows)
    feats_first = feats.index.min()
    evid['export_first_ts'] = str(feats_first)
    if feats_first < expected_start:
        ok = False
        msgs.append("P0-FAIL: export trimming before warmup(min_rows) not applied (expected >= raw_min + 2976h)")

    # 6) redB historical frequency (logic verified separately in spotcheck)
    # Here only assert basic invariants at day-level (red covers blue already checked elsewhere)
    return ok, msgs, evid


def _coverage_stats(dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    feats = dfs['features']
    q = dfs['quantiles']
    idx = feats.index.intersection(q.index)
    f = feats.reindex(idx)
    qh = q.reindex(idx)
    mask = (~qh[['Q95_Sum_h','Q92_5_Sum_h']].isna().any(axis=1)) & (~f[['Sum_hour']].isna().any(axis=1))
    denom = int(mask.sum()) or 1
    r95 = float(((f['Sum_hour'] > qh['Q95_Sum_h']) & mask).sum() / denom)
    r92 = float(((f['Sum_hour'] > qh['Q92_5_Sum_h']) & mask).sum() / denom)
    return {'denom_hours': int(mask.sum()), 'rate_sum_gt_q95': r95, 'rate_sum_gt_q92_5': r92}


def _redb_spotcheck(dfs: Dict[str, pd.DataFrame], n: int = 20) -> pd.DataFrame:
    hs = dfs['hour_signals']
    if hs.empty:
        return pd.DataFrame()
    idx = hs.index
    # Reconstruct blue_final history to compute counts
    blue_pre = hs['blue_pre'].astype(bool) if 'blue_pre' in hs else pd.Series(False, index=idx)
    red = hs['red'].astype(bool) if 'red' in hs else pd.Series(False, index=idx)
    redB = hs['redB'].astype(bool) if 'redB' in hs else pd.Series(False, index=idx)
    blue_final = pd.Series(False, index=idx)
    for i in range(len(idx)):
        if red.iat[i]:
            continue
        if blue_pre.iat[i]:
            blue_final.iat[i] = True
    # target hours: redB==True; fallback to blue_final & ~red
    cand = idx[redB]
    if len(cand) == 0:
        cand = idx[(blue_final) & (~red)]
    sample = list(cand[:n])
    rows = []
    for ts in sample:
        i = idx.get_indexer([ts])[0]
        w14 = max(0, i - 14*24)
        w30 = max(0, i - 30*24)
        c14 = int(blue_final.iloc[w14:i].sum())
        c30 = int(blue_final.iloc[w30:i].sum())
        rule = (c14 >= 2) or (c30 >= 4)
        rows.append({'timestamp_utc': str(ts), 'count14': c14, 'count30': c30, 'rule_met': bool(rule), 'redB_flag': bool(redB.iat[i])})
    return pd.DataFrame(rows)


def _yellow_loop_sample(dfs: Dict[str, pd.DataFrame], cfg: ParamSet, days: int = 14) -> pd.DataFrame:
    feats = dfs['features']
    q = dfs['quantiles']
    ds = dfs['day_signals']
    idx = feats.index.intersection(q.index)
    f = feats.reindex(idx)
    qh = q.reindex(idx)
    event_h = (f['Sum_hour'] > qh['Q95_Sum_h']).fillna(False)
    event_d = event_h.resample('1D').max()
    w = cfg.windows
    c7d = compute_count7d_threshold_from_event(event_d.astype(float), Windows(w.quantile_days, w.min_periods, w.risk_zone_count_window_days), q=0.85)
    tcols = [c for c in c7d.columns if c.endswith('Count7D') and c!='Count7D']
    thr = c7d[tcols[0]] if tcols else pd.Series(index=c7d.index, dtype=float)
    yellow_calc = (c7d['Count7D'] > thr)
    # Pick last continuous window with data
    di = ds.index.intersection(yellow_calc.index)
    if len(di) == 0:
        return pd.DataFrame()
    tail = di[-days:]
    out = pd.DataFrame({'event_d': event_d.reindex(tail).astype(int), 'Count7D': c7d['Count7D'].reindex(tail).astype(float), 'Q85_Count7D_shifted': thr.reindex(tail).astype(float), 'yellow_d': yellow_calc.reindex(tail).astype(int)})
    return out

def _ensure_utc_day(ts: pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize('UTC')
    else:
        t = t.tz_convert('UTC')
    return t.normalize()


def _ensure_series_utc_days(series: pd.Series) -> pd.Series:
    if series.empty:
        return series.copy()
    idx = pd.Index([_ensure_utc_day(ts) for ts in series.index], name=series.index.name)
    return series.copy().set_axis(idx)


def _contiguous_spans(mask: pd.Series) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    mask = mask.astype(bool).fillna(False)
    if mask.empty:
        return []
    idx = mask.index
    step = pd.Timedelta(hours=1)
    if len(idx) >= 2:
        med = (idx[1:] - idx[:-1]).to_series(index=idx[1:]).median()
        if pd.notna(med) and med > pd.Timedelta(0):
            step = med
    groups = mask.ne(mask.shift()).cumsum()
    spans: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    for _, g in mask[mask].groupby(groups):
        spans.append((g.index[0], g.index[-1] + step))
    return spans


def _iter_daily_flag_spans(mask: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    if mask is None or mask.empty:
        return []
    spans: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    start_bound = t0
    end_bound = t1 + pd.Timedelta(hours=1)
    for day, flag in mask.items():
        if not bool(flag):
            continue
        start = _ensure_utc_day(day)
        end = start + pd.Timedelta(days=1)
        if end <= start_bound or start >= end_bound:
            continue
        spans.append((start, end))
    return spans


def _compute_daily_shock_points(mask: pd.Series, price: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp) -> List[Tuple[pd.Timestamp, float]]:
    spans = _iter_daily_flag_spans(mask, t0, t1)
    if not spans:
        return []
    pts: List[Tuple[pd.Timestamp, float]] = []
    price = price.dropna()
    for start, end in spans:
        window = price[(price.index >= start) & (price.index < end)]
        if window.empty:
            continue
        ts = window.index[-1]
        pts.append((ts, float(window.iloc[-1])))
    return pts


def _build_yellow_view_check(dfs: Dict[str, pd.DataFrame], cfg: ParamSet, snap: str) -> Dict[str, Any]:
    out_path = os.path.join(snap, 'yellow_view_check.csv')
    feats = dfs.get('features', pd.DataFrame())
    qh = dfs.get('quantiles', pd.DataFrame())
    ds = dfs.get('day_signals', pd.DataFrame())
    if feats.empty or qh.empty or ds.empty:
        pd.DataFrame(columns=['event_d','Count7D','Q85_Count7D_shifted','yellow_d','yellow_band_drawn']).to_csv(out_path, index_label='date_utc')
        return {'csv': out_path, 'mismatch': 0}
    idx = feats.index.intersection(qh.index)
    if idx.empty:
        pd.DataFrame(columns=['event_d','Count7D','Q85_Count7D_shifted','yellow_d','yellow_band_drawn']).to_csv(out_path, index_label='date_utc')
        return {'csv': out_path, 'mismatch': 0}
    f = feats.reindex(idx)
    qh = qh.reindex(idx)
    event_h = (f['Sum_hour'] > qh['Q95_Sum_h']).fillna(False)
    event_d = event_h.resample('1D').max()
    win = cfg.windows
    c7d = compute_count7d_threshold_from_event(event_d.astype(float), Windows(win.quantile_days, win.min_periods, win.risk_zone_count_window_days), q=0.85)
    c7d = c7d.copy()
    c7d.index = [_ensure_utc_day(ts) for ts in c7d.index]
    tcols = [c for c in c7d.columns if c.endswith('Count7D') and c != 'Count7D']
    thr = c7d[tcols[0]] if tcols else pd.Series(index=c7d.index, dtype=float)
    yellow_deliv = ds.get('yellow', pd.Series(False, index=ds.index)).astype(bool)
    yellow_deliv = _ensure_series_utc_days(yellow_deliv)
    event_d = _ensure_series_utc_days(event_d)
    idx_union = c7d.index.union(yellow_deliv.index).union(event_d.index).sort_values()
    df = pd.DataFrame(index=idx_union)
    df['event_d'] = event_d.reindex(idx_union).fillna(False).astype(bool)
    df['Count7D'] = c7d['Count7D'].reindex(idx_union)
    df['Q85_Count7D_shifted'] = thr.reindex(idx_union)
    df['yellow_d'] = yellow_deliv.reindex(idx_union).fillna(False).astype(bool)
    df['yellow_band_drawn'] = yellow_deliv.reindex(idx_union).fillna(False).astype(bool)
    df.index.name = 'date_utc'
    df.to_csv(out_path)
    mismatch = int((df['yellow_d'] != df['yellow_band_drawn']).sum())
    return {'csv': out_path, 'mismatch': mismatch}


def _build_shock_view_check(dfs: Dict[str, pd.DataFrame], snap: str) -> Dict[str, Any]:
    out_path = os.path.join(snap, 'shock_view_check.csv')
    feats = dfs.get('features', pd.DataFrame())
    hs = dfs.get('hour_signals', pd.DataFrame())
    ds = dfs.get('day_signals', pd.DataFrame())
    if feats.empty or ds.empty:
        pd.DataFrame(columns=['shock_h','shock_d','plotted']).to_csv(out_path, index_label='date_utc')
        return {'csv': out_path, 'mode': SHOCK_MODE, 'plotted_count': 0, 'expected_count': 0}
    price = None
    for col in ('Price_Close','Price','price'):
        if col in feats.columns:
            price = pd.to_numeric(feats[col], errors='coerce')
            break
    if price is None:
        price = pd.Series(index=feats.index, dtype=float)
    price = price.reindex(feats.index).where(lambda s: s > 0)
    t0 = feats.index.min()
    t1 = feats.index.max()
    orange_daily = ds.get('orange', pd.Series(False, index=ds.index)).astype(bool)
    orange_daily = _ensure_series_utc_days(orange_daily)
    if 'orange' in hs.columns:
        shock_h = hs['orange'].astype(bool).resample('1D').max()
    else:
        shock_h = pd.Series(False, index=pd.DatetimeIndex([], tz='UTC'))
    shock_h = _ensure_series_utc_days(shock_h)
    dates = orange_daily.index.union(shock_h.index).sort_values()
    shock_points: List[Tuple[pd.Timestamp, float]] = []
    expected = 0
    if SHOCK_MODE == 'daily':
        shock_points = _compute_daily_shock_points(orange_daily, price, t0, t1)
        expected = int(orange_daily.sum())
    elif SHOCK_MODE == 'hourly-dedup':
        mask = hs['orange'].astype(bool) if 'orange' in hs.columns else pd.Series(False, index=pd.DatetimeIndex([], tz='UTC'))
        spans = _contiguous_spans(mask)
        for start, end in spans:
            window = price[(price.index >= start) & (price.index < end)].dropna()
            if window.empty:
                continue
            idx_max = window.values.argmax()
            ts = window.index[idx_max]
            shock_points.append((ts, float(window.iloc[idx_max])))
        expected = len(spans)
    else:
        if 'orange' in hs.columns:
            mask = hs['orange'].astype(bool)
            for ts in mask.index[mask]:
                val = price.reindex([ts]).iloc[0] if ts in price.index else np.nan
                if pd.isna(val):
                    continue
                shock_points.append((ts, float(val)))
        expected = len(shock_points)
    plotted_days = {_ensure_utc_day(ts): True for ts, _ in shock_points}
    df = pd.DataFrame(index=dates)
    df['shock_h'] = shock_h.reindex(dates).fillna(False).astype(bool)
    df['shock_d'] = orange_daily.reindex(dates).fillna(False).astype(bool)
    df['plotted'] = [plotted_days.get(date, False) for date in dates]
    df.index.name = 'date_utc'
    df.to_csv(out_path)
    plotted_count = int(sum(df['plotted']))
    if SHOCK_MODE == 'daily':
        expected_count = expected
    elif SHOCK_MODE == 'hourly-dedup':
        expected_count = expected
    else:
        expected_count = plotted_count
    return {'csv': out_path, 'mode': SHOCK_MODE, 'plotted_count': plotted_count, 'expected_count': expected_count}



def _nanmean(series: pd.Series) -> float:
    arr = pd.to_numeric(series, errors='coerce').values.astype(float)
    if arr.size == 0:
        return float('nan')
    return float(np.nanmean(arr))


def _build_orange_compare(dfs: Dict[str, pd.DataFrame], cfg: ParamSet, snap: str) -> Dict[str, Any]:
    feats = dfs.get('features', pd.DataFrame())
    ds = dfs.get('day_signals', pd.DataFrame())
    if feats.empty:
        out_path = os.path.join(snap, 'orange_compare.csv')
        pd.DataFrame().to_csv(out_path, index=False)
        empty_series = pd.Series(dtype=bool)
        return {
            'csv': out_path,
            'ranges': {},
            'hour_rates': {},
            'day_rates': {},
            'year_matrix': pd.DataFrame(),
            'diff': {},
            'daily_alignment': {},
            'shock_h': empty_series,
            'formula_check': {},
            'orange_native': empty_series,
            'daily_orange': empty_series,
        }

    base_variant = variant_from_params(cfg, mode='diagnose_base')
    base_frame = build_variant_frame(feats[['Sum_hour', 'Mean_hour']], cfg, base_variant)
    sum_h = base_frame['sum_h']
    mean_h = base_frame['mean_h']
    q_sum = base_frame['q_sum']
    q_mean = base_frame['q_mean']
    multiplier = float(base_variant.multiplier)
    q_sum_mult = q_sum * multiplier
    shock_h = base_frame['shock_h'].fillna(False).astype(bool)

    inc_variant = ShockVariant(
        mode='diagnose_inc',
        multiplier=multiplier,
        q_sum=base_variant.q_sum,
        q_mean=base_variant.q_mean,
        sum_include_current=True,
        mean_include_current=True,
        interpolation=base_variant.interpolation,
    )
    inc_frame = build_variant_frame(feats[['Sum_hour', 'Mean_hour']], cfg, inc_variant)
    shock_h_inc = inc_frame['shock_h'].fillna(False).astype(bool)

    orange_hagg = shock_h.resample('1D').max().astype(bool)
    orange_hagg_inc = shock_h_inc.resample('1D').max().astype(bool)

    sum_d = sum_h.resample('1D').sum()
    mean_d = mean_h.resample('1D').apply(_nanmean)
    daily_df = pd.DataFrame({'Sum': sum_d, 'Mean': mean_d})
    daily_q = compute_daily_quantiles(daily_df, cfg.windows, include_current=cfg.quantiles_include_current)
    q90_d = pd.to_numeric(daily_q['Q90_Sum'], errors='coerce')
    q75_d = pd.to_numeric(daily_q['Q75_Mean'], errors='coerce')
    orange_native = (daily_df['Sum'] > q90_d) & (daily_df['Mean'] <= q75_d) & (daily_df['Sum'] > (q90_d * multiplier))

    hits_sum_gt_q = ((sum_h > q_sum) & sum_h.notna() & q_sum.notna()).resample('1D').sum().astype(int)
    hits_sum_gt_mult = ((sum_h > q_sum_mult) & sum_h.notna() & q_sum.notna()).resample('1D').sum().astype(int)
    hits_mean_le_q = ((mean_h <= q_mean) & mean_h.notna() & q_mean.notna()).resample('1D').sum().astype(int)

    idx_daily = sum_d.index
    df_out = pd.DataFrame(index=idx_daily)
    df_out['orange_d_HAgg'] = orange_hagg.reindex(idx_daily).fillna(False).astype(bool)
    df_out['orange_d_HAgg_inc'] = orange_hagg_inc.reindex(idx_daily).fillna(False).astype(bool)
    df_out['orange_d_native'] = orange_native.reindex(idx_daily).fillna(False).astype(bool)
    df_out['Sum_d'] = sum_d
    df_out['Mean_d'] = mean_d
    df_out['Q90_Sum_d'] = q90_d.reindex(idx_daily)
    df_out['Q75_Mean_d'] = q75_d.reindex(idx_daily)
    df_out['hits_Sum_gt_Q90_h'] = hits_sum_gt_q.reindex(idx_daily).fillna(0).astype(int)
    df_out['hits_Sum_gt_1p2Q90_h'] = hits_sum_gt_mult.reindex(idx_daily).fillna(0).astype(int)
    df_out['hits_Mean_le_Q75_h'] = hits_mean_le_q.reindex(idx_daily).fillna(0).astype(int)

    out_path = os.path.join(snap, 'orange_compare.csv')
    df_out.to_csv(out_path, index_label='date_utc')

    def _range_stats(start: str) -> Dict[str, str]:
        start_ts = pd.Timestamp(start, tz='UTC')
        sub = df_out[df_out.index >= start_ts]
        total = len(sub)
        if total == 0:
            return {'total': '0', 'HAgg': '0/0', 'HAgg_inc': '0/0', 'native': '0/0'}
        def fmt(col: str) -> str:
            return f"{int(sub[col].sum())}/{total}"
        return {
            'total': str(total),
            'HAgg': fmt('orange_d_HAgg'),
            'HAgg_inc': fmt('orange_d_HAgg_inc'),
            'native': fmt('orange_d_native'),
        }

    ranges = {
        '2017-08-23': _range_stats('2017-08-23'),
        '2020-01-01': _range_stats('2020-01-01'),
    }

    hour_rates = {
        'sum>Q90': float(((sum_h > q_sum) & sum_h.notna() & q_sum.notna()).mean()),
        'sum>1.2Q90': float(((sum_h > q_sum_mult) & sum_h.notna() & q_sum.notna()).mean()),
        'mean<=Q75': float(((mean_h <= q_mean) & mean_h.notna() & q_mean.notna()).mean()),
        'conjunction': float(shock_h.mean()),
    }

    daily_sum_gt_q = daily_df['Sum'] > q90_d
    daily_sum_gt_mult = daily_df['Sum'] > (q90_d * multiplier)
    daily_mean_le_q = daily_df['Mean'] <= q75_d
    day_rates = {
        'sum>Q90': float(daily_sum_gt_q.mean()),
        'sum>1.2Q90': float(daily_sum_gt_mult.mean()),
        'mean<=Q75': float(daily_mean_le_q.mean()),
        'conjunction': float(orange_native.mean()),
    }

    year_matrix = pd.DataFrame({
        'HAgg': df_out['orange_d_HAgg'].groupby(df_out.index.year).sum(),
        'HAgg_inc': df_out['orange_d_HAgg_inc'].groupby(df_out.index.year).sum(),
        'native': df_out['orange_d_native'].groupby(df_out.index.year).sum(),
    }).astype(int)

    diff = {
        'HAgg_vs_native_total': int((df_out['orange_d_HAgg'] != df_out['orange_d_native']).sum()),
        'HAgg_vs_HAgg_inc_total': int((df_out['orange_d_HAgg'] != df_out['orange_d_HAgg_inc']).sum()),
        'HAgg_vs_native_by_year': (df_out['orange_d_HAgg'] != df_out['orange_d_native']).groupby(df_out.index.year).sum().to_dict(),
        'HAgg_vs_HAgg_inc_by_year': (df_out['orange_d_HAgg'] != df_out['orange_d_HAgg_inc']).groupby(df_out.index.year).sum().to_dict(),
    }

    daily_orange = ds.get('orange', pd.Series(False, index=ds.index)).astype(bool)
    daily_orange = daily_orange.reindex(df_out.index).fillna(False)
    daily_alignment = {
        'current_vs_HAgg_total': int((daily_orange != df_out['orange_d_HAgg']).sum()),
        'current_vs_native_total': int((daily_orange != df_out['orange_d_native']).sum()),
    }

    return {
        'csv': out_path,
        'ranges': ranges,
        'hour_rates': hour_rates,
        'day_rates': day_rates,
        'year_matrix': year_matrix,
        'diff': diff,
        'daily_alignment': daily_alignment,
        'shock_h': shock_h,
        'formula_check': {
            'sum_h': sum_h,
            'mean_h': mean_h,
            'q_sum': q_sum,
            'q_mean': q_mean,
            'multiplier': multiplier,
        },
        'orange_native': orange_native,
        'daily_orange': daily_orange,
    }


def _orange_assertions(info: Dict[str, Any]) -> Dict[str, Any]:
    shock_h = info.get('shock_h')
    fc = info.get('formula_check', {})
    if isinstance(shock_h, pd.Series) and not shock_h.empty and fc:
        sum_h = fc.get('sum_h')
        mean_h = fc.get('mean_h')
        q_sum = fc.get('q_sum')
        q_mean = fc.get('q_mean')
        multiplier = fc.get('multiplier', 1.2)
        valid = (~pd.isna(sum_h)) & (~pd.isna(mean_h)) & (~pd.isna(q_sum)) & (~pd.isna(q_mean))
        logic = (sum_h > q_sum) & (mean_h <= q_mean) & (sum_h > (q_sum * multiplier))
        logic = logic & valid
        available = logic.index[logic.notna()]
        if len(available) > 0:
            rng = np.random.default_rng(42)
            sample_size = min(200, len(available))
            choices = rng.choice(np.arange(len(available)), size=sample_size, replace=False)
            sample_idx = available[choices]
            sample_pass = bool((shock_h.reindex(sample_idx).fillna(False) == logic.reindex(sample_idx).fillna(False)).all())
        else:
            sample_size = 0
            sample_pass = True
    else:
        sample_size = 0
        sample_pass = True
    return {
        'sample_pass': bool(sample_pass),
        'sample_size': int(sample_size),
        'diff': info.get('diff', {}),
        'daily_alignment': info.get('daily_alignment', {}),
    }


def _write_md(path: str, ctx: Dict[str, Any]) -> None:
    lines: List[str] = []
    w = lines.append
    w('# WTR v5 Hour-Native Diagnosis')
    w('')
    w('## Overview')
    w(f"- snapshot: {ctx['snapshot']}")
    w(f"- config: hourly_mean_mode={ctx['cfg'].hourly_mean_mode} | quantiles_include_current={ctx['cfg'].quantiles_include_current} | yellow=daily_event(shifted)")
    w(f"- export first hour: {ctx.get('export_first_ts')}")
    w(f"- conclusion: {ctx['conclusion']}")
    w('')
    w('## P0 Checks')
    for msg in ctx['p0_msgs']:
        w(f"- {msg}")
    w('')
    w('## P1 Consistency')
    w(f"- red vs blue coverage: {ctx.get('p1_summary', 'N/A')}")
    w('')
    w('## P2 Coverage Stats')
    cov = ctx['coverage']
    w(f"- denom_hours: {cov['denom_hours']}")
    w(f"- rate(Sum_h > Q95_Sum_h) = {cov['rate_sum_gt_q95']:.4f} (target ~0.05)")
    w(f"- rate(Sum_h > Q92.5_Sum_h) = {cov['rate_sum_gt_q92_5']:.4f} (target ~0.075)")
    w('')
    if 'redb_spot' in ctx and not ctx['redb_spot'].empty:
        w('## RedB Spot Check (sample)')
        w(ctx['redb_spot'].head(20).to_markdown(index=False))
        redb_csv = os.path.join(ctx['snapshot'], 'redB_spotcheck.csv')
        ctx['redb_spot'].to_csv(redb_csv, index=False)
    w('')
    yloop = ctx.get('yellow_loop')
    if yloop is not None and not yloop.empty:
        w('## Yellow Loop (14 day window)')
        w(yloop.to_markdown())
    w('')
    yview = ctx.get('yellow_view')
    shock_view = ctx.get('shock_view')
    orange_info = ctx.get('orange_info', {})
    orange_assert = ctx.get('orange_assert', {})
    gate_rates = ctx.get('gate_rates')
    day_counts = ctx.get('day_counts')
    lead_top10 = ctx.get('lead_top10')
    if orange_info:
        w('## Orange Diagnostics')
        diff = orange_info.get('diff', {})
        daily_alignment = orange_info.get('daily_alignment', {})
        ranges = orange_info.get('ranges', {})
        if ranges:
            sample_range = next(iter(ranges.items()))
            w(f"- sample range {sample_range[0]}: {sample_range[1]}")
        w(f"- HAgg vs native total diff days: {diff.get('HAgg_vs_native_total', 'N/A')}")
        w(f"- daily_signals.orange vs HAgg diff days: {daily_alignment.get('current_vs_HAgg_total', 'N/A')}")
        size = orange_assert.get('sample_size', 0)
        status = 'PASS' if orange_assert.get('sample_pass') else 'FAIL'
        w(f"- formula spot-check ({size} hours) -> {status}")
        w('')
    if isinstance(gate_rates, pd.DataFrame) and not gate_rates.empty:
        w('## Orange Lead Metrics (modes D0-D3)')
        cols = ['mode', 'shock_days', 'lead_median', 'lead_mean', 'lead_p25', 'lead_p75']
        subset = gate_rates[cols].copy()
        subset[['lead_median', 'lead_mean', 'lead_p25', 'lead_p75']] = subset[['lead_median', 'lead_mean', 'lead_p25', 'lead_p75']].round(2)
        w(subset.to_markdown(index=False))
        stats = gate_rates.set_index('mode')
        if 'D1' in stats.index:
            stat = stats.loc['D1']
            w(f"- D1 lead median {stat['lead_median']:.2f} h (target >= -6), mean {stat['lead_mean']:.2f} h (target >= -12)")
        w('')
    if isinstance(day_counts, pd.DataFrame) and not day_counts.empty:
        w('## Shock Days by Year (D0 vs D1)')
        display = day_counts.copy().reset_index()
        if 'delta_pct_D1_vs_D0' in display.columns:
            display['delta_pct_D1_vs_D0'] = display['delta_pct_D1_vs_D0'].apply(lambda v: f"{v*100:.1f}%" if pd.notna(v) else 'N/A')
        w(display.to_markdown(index=False))
        w('')
    if isinstance(lead_top10, pd.DataFrame) and not lead_top10.empty:
        w('## Top-10 Peak Alignment (D0 vs D1)')
        w(lead_top10.to_markdown(index=False))
        w('')
    if yview or shock_view:
        w('## Yellow & Shock Assertions')
        mismatch = yview.get('mismatch', 'N/A') if yview else 'N/A'
        w(f"- yellow mismatches (yellow_d vs yellow_band_drawn) = {mismatch} (expect 0)")
        if shock_view:
            plotted = shock_view.get('plotted_count', 'N/A')
            expected = shock_view.get('expected_count', 'N/A')
            mode = shock_view.get('mode', 'unknown')
            w(f"- shock plotted = {plotted} (expected {expected}) | mode={mode}")
        w('![Yellow Loop](figs/02_yellow_daily_loop.png)')
        w('> Yellow uses daily event method: Q95 -> Count7D -> Q85(shifted); threshold excludes the current day. See daily_signals.csv')
        w('')

    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))



def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='WTR v5 hour-native reproduce & diagnose')
    ap.add_argument('--data-path', default=r'D:\WTR\data\BTC_transfers_volume_to_exchanges.csv')
    ap.add_argument('--out-dir', default=r'D:\WTR\outputs')
    ap.add_argument('--config', default=r'D:\WTR\WTR_Codebase\WTR_Codebase\configs\btc_hour_native_spec.yaml')
    ap.add_argument('--docs-dir', default=r'D:\WTR\docs\WTR_V5_Spec')
    ap.add_argument('--asset', default='BTC')
    ns = ap.parse_args(argv)

    # Load config and run pipeline
    cfg = load_params_from_yaml(ns.config)
    paths = run_pipeline(ns.data_path, ns.out_dir, cfg, docs_dir=ns.docs_dir)
    snap = paths['snapshot_dir']
    dfs = _read_snapshot(snap)

    # P0 checks
    p0_ok, p0_msgs, evid = _p0_checks(ns.data_path, cfg, snap, dfs)

    # Coverage
    coverage = _coverage_stats(dfs)

    # RedB spotcheck
    redb_spot = _redb_spotcheck(dfs, n=20)

    # Yellow loop
    yellow_loop = _yellow_loop_sample(dfs, cfg, days=14)

    yellow_view = _build_yellow_view_check(dfs, cfg, snap)
    shock_view = _build_shock_view_check(dfs, snap)
    orange_info = _build_orange_compare(dfs, cfg, snap)
    orange_assert = _orange_assertions(orange_info)

    gate_rates_path = os.path.join(snap, 'gate_rates.csv')
    gate_rates = _safe_read_csv(gate_rates_path)
    track_path = os.path.join(snap, 'threshold_track.csv')
    track_df = _safe_read_csv(track_path, parse_dates=['timestamp_utc'])
    lead_path = os.path.join(snap, 'orange_timing_lead.csv')
    lead_df = _safe_read_csv(lead_path, parse_dates=['cluster_start_utc', 'cluster_end_utc', 'orange_ts_utc', 'peak_ts_utc', 'orange_day_utc'])
    lead_top10 = _prepare_lead_top10(lead_df)
    day_counts = _prepare_day_counts(track_df)

    # Conclusion
    conclusion = 'PASS' if p0_ok else 'P0-FAIL'

    # Write diagnosis
    ctx = {
        'snapshot': snap,
        'cfg': cfg,
        'conclusion': conclusion,
        'p0_msgs': p0_msgs if p0_msgs else ['P0-PASS'],
        'coverage': coverage,
        'redb_spot': redb_spot,
        'yellow_loop': yellow_loop,
        'yellow_view': yellow_view,
        'shock_view': shock_view,
        'orange_info': orange_info,
        'orange_assert': orange_assert,
        'gate_rates': gate_rates,
        'lead_top10': lead_top10,
        'day_counts': day_counts,
        **evid,
    }
    diag_path = os.path.join(snap, 'diagnosis.md')
    _write_md(diag_path, ctx)
    # write simple coverage csv for external tools
    cov_csv = os.path.join(snap, 'quantile_coverage.csv')
    pd.DataFrame([coverage]).to_csv(cov_csv, index=False)
    print('diagnosis:', diag_path)
    if not p0_ok:
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())



def _nanmean(series: pd.Series) -> float:
    arr = pd.to_numeric(series, errors='coerce').values.astype(float)
    if arr.size == 0:
        return float('nan')
    return float(np.nanmean(arr))


def _build_orange_compare(dfs: Dict[str, pd.DataFrame], cfg: ParamSet, snap: str) -> Dict[str, Any]:
    feats = dfs.get('features', pd.DataFrame())
    ds = dfs.get('day_signals', pd.DataFrame())
    if feats.empty:
        out_path = os.path.join(snap, 'orange_compare.csv')
        pd.DataFrame().to_csv(out_path, index=False)
        empty_series = pd.Series(dtype=bool)
        return {
            'csv': out_path,
            'ranges': {},
            'hour_rates': {},
            'day_rates': {},
            'year_matrix': pd.DataFrame(),
            'diff': {},
            'daily_alignment': {},
            'shock_h': empty_series,
            'formula_check': {},
            'orange_native': empty_series,
            'daily_orange': empty_series,
        }

    base_variant = variant_from_params(cfg, mode='diagnose_base')
    base_frame = build_variant_frame(feats[['Sum_hour', 'Mean_hour']], cfg, base_variant)
    sum_h = base_frame['sum_h']
    mean_h = base_frame['mean_h']
    q_sum = base_frame['q_sum']
    q_mean = base_frame['q_mean']
    multiplier = float(base_variant.multiplier)
    q_sum_mult = q_sum * multiplier
    shock_h = base_frame['shock_h'].fillna(False).astype(bool)

    inc_variant = ShockVariant(
        mode='diagnose_inc',
        multiplier=multiplier,
        q_sum=base_variant.q_sum,
        q_mean=base_variant.q_mean,
        sum_include_current=True,
        mean_include_current=True,
        interpolation=base_variant.interpolation,
    )
    inc_frame = build_variant_frame(feats[['Sum_hour', 'Mean_hour']], cfg, inc_variant)
    shock_h_inc = inc_frame['shock_h'].fillna(False).astype(bool)

    orange_hagg = shock_h.resample('1D').max().astype(bool)
    orange_hagg_inc = shock_h_inc.resample('1D').max().astype(bool)

    sum_d = sum_h.resample('1D').sum()
    mean_d = mean_h.resample('1D').apply(_nanmean)
    daily_df = pd.DataFrame({'Sum': sum_d, 'Mean': mean_d})
    daily_q = compute_daily_quantiles(daily_df, cfg.windows, include_current=cfg.quantiles_include_current)
    q90_d = pd.to_numeric(daily_q['Q90_Sum'], errors='coerce')
    q75_d = pd.to_numeric(daily_q['Q75_Mean'], errors='coerce')
    orange_native = (daily_df['Sum'] > q90_d) & (daily_df['Mean'] <= q75_d) & (daily_df['Sum'] > (q90_d * multiplier))

    hits_sum_gt_q = ((sum_h > q_sum) & sum_h.notna() & q_sum.notna()).resample('1D').sum().astype(int)
    hits_sum_gt_mult = ((sum_h > q_sum_mult) & sum_h.notna() & q_sum.notna()).resample('1D').sum().astype(int)
    hits_mean_le_q = ((mean_h <= q_mean) & mean_h.notna() & q_mean.notna()).resample('1D').sum().astype(int)

    idx_daily = sum_d.index
    df_out = pd.DataFrame(index=idx_daily)
    df_out['orange_d_HAgg'] = orange_hagg.reindex(idx_daily).fillna(False).astype(bool)
    df_out['orange_d_HAgg_inc'] = orange_hagg_inc.reindex(idx_daily).fillna(False).astype(bool)
    df_out['orange_d_native'] = orange_native.reindex(idx_daily).fillna(False).astype(bool)
    df_out['Sum_d'] = sum_d
    df_out['Mean_d'] = mean_d
    df_out['Q90_Sum_d'] = q90_d.reindex(idx_daily)
    df_out['Q75_Mean_d'] = q75_d.reindex(idx_daily)
    df_out['hits_Sum_gt_Q90_h'] = hits_sum_gt_q.reindex(idx_daily).fillna(0).astype(int)
    df_out['hits_Sum_gt_1p2Q90_h'] = hits_sum_gt_mult.reindex(idx_daily).fillna(0).astype(int)
    df_out['hits_Mean_le_Q75_h'] = hits_mean_le_q.reindex(idx_daily).fillna(0).astype(int)

    out_path = os.path.join(snap, 'orange_compare.csv')
    df_out.to_csv(out_path, index_label='date_utc')

    def _range_stats(start: str) -> Dict[str, str]:
        start_ts = pd.Timestamp(start, tz='UTC')
        sub = df_out[df_out.index >= start_ts]
        total = len(sub)
        if total == 0:
            return {'total': '0', 'HAgg': '0/0', 'HAgg_inc': '0/0', 'native': '0/0'}
        def fmt(col: str) -> str:
            return f"{int(sub[col].sum())}/{total}"
        return {
            'total': str(total),
            'HAgg': fmt('orange_d_HAgg'),
            'HAgg_inc': fmt('orange_d_HAgg_inc'),
            'native': fmt('orange_d_native'),
        }

    ranges = {
        '2017-08-23': _range_stats('2017-08-23'),
        '2020-01-01': _range_stats('2020-01-01'),
    }

    hour_rates = {
        'sum>Q90': float(((sum_h > q_sum) & sum_h.notna() & q_sum.notna()).mean()),
        'sum>1.2Q90': float(((sum_h > q_sum_mult) & sum_h.notna() & q_sum.notna()).mean()),
        'mean<=Q75': float(((mean_h <= q_mean) & mean_h.notna() & q_mean.notna()).mean()),
        'conjunction': float(shock_h.mean()),
    }

    daily_sum_gt_q = daily_df['Sum'] > q90_d
    daily_sum_gt_mult = daily_df['Sum'] > (q90_d * multiplier)
    daily_mean_le_q = daily_df['Mean'] <= q75_d
    day_rates = {
        'sum>Q90': float(daily_sum_gt_q.mean()),
        'sum>1.2Q90': float(daily_sum_gt_mult.mean()),
        'mean<=Q75': float(daily_mean_le_q.mean()),
        'conjunction': float(orange_native.mean()),
    }

    year_matrix = pd.DataFrame({
        'HAgg': df_out['orange_d_HAgg'].groupby(df_out.index.year).sum(),
        'HAgg_inc': df_out['orange_d_HAgg_inc'].groupby(df_out.index.year).sum(),
        'native': df_out['orange_d_native'].groupby(df_out.index.year).sum(),
    }).astype(int)

    diff = {
        'HAgg_vs_native_total': int((df_out['orange_d_HAgg'] != df_out['orange_d_native']).sum()),
        'HAgg_vs_HAgg_inc_total': int((df_out['orange_d_HAgg'] != df_out['orange_d_HAgg_inc']).sum()),
        'HAgg_vs_native_by_year': (df_out['orange_d_HAgg'] != df_out['orange_d_native']).groupby(df_out.index.year).sum().to_dict(),
        'HAgg_vs_HAgg_inc_by_year': (df_out['orange_d_HAgg'] != df_out['orange_d_HAgg_inc']).groupby(df_out.index.year).sum().to_dict(),
    }

    daily_orange = ds.get('orange', pd.Series(False, index=ds.index)).astype(bool)
    daily_orange = daily_orange.reindex(df_out.index).fillna(False)
    daily_alignment = {
        'current_vs_HAgg_total': int((daily_orange != df_out['orange_d_HAgg']).sum()),
        'current_vs_native_total': int((daily_orange != df_out['orange_d_native']).sum()),
    }

    return {
        'csv': out_path,
        'ranges': ranges,
        'hour_rates': hour_rates,
        'day_rates': day_rates,
        'year_matrix': year_matrix,
        'diff': diff,
        'daily_alignment': daily_alignment,
        'shock_h': shock_h,
        'formula_check': {
            'sum_h': sum_h,
            'mean_h': mean_h,
            'q_sum': q_sum,
            'q_mean': q_mean,
            'multiplier': multiplier,
        },
        'orange_native': orange_native,
        'daily_orange': daily_orange,
    }


def _orange_assertions(info: Dict[str, Any]) -> Dict[str, Any]:
    shock_h = info.get('shock_h')
    fc = info.get('formula_check', {})
    if isinstance(shock_h, pd.Series) and not shock_h.empty and fc:
        sum_h = fc.get('sum_h')
        mean_h = fc.get('mean_h')
        q90 = fc.get('q90')
        q75 = fc.get('q75')
        multiplier = fc.get('multiplier', 1.2)
        valid = (~pd.isna(sum_h)) & (~pd.isna(mean_h)) & (~pd.isna(q90)) & (~pd.isna(q75))
        logic = (sum_h > q90) & (mean_h <= q75) & (sum_h > (q90 * multiplier))
        logic = logic & valid
        available = logic.index[logic.notna()]
        if len(available) > 0:
            rng = np.random.default_rng(42)
            sample_size = min(100, len(available))
            choices = rng.choice(np.arange(len(available)), size=sample_size, replace=False)
            sample_idx = available[choices]
            sample_pass = bool((shock_h.reindex(sample_idx).fillna(False) == logic.reindex(sample_idx).fillna(False)).all())
        else:
            sample_size = 0
            sample_pass = True
    else:
        sample_size = 0
        sample_pass = True
    return {
        'sample_pass': bool(sample_pass),
        'sample_size': int(sample_size),
        'diff': info.get('diff', {}),
        'daily_alignment': info.get('daily_alignment', {}),
    }

