from __future__ import annotations
import argparse
import os
from typing import Optional, Tuple, List

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from wtr_v5.quantiles import compute_daily_quantiles
from wtr_v5.params import Windows


def _read_hourly(snapshot_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fh = os.path.join(snapshot_dir, 'hourly_features.csv')
    qh = os.path.join(snapshot_dir, 'hourly_quantiles.csv')
    if not os.path.isfile(fh) or not os.path.isfile(qh):
        raise FileNotFoundError('hourly_features.csv or hourly_quantiles.csv not found in snapshot dir')
    feats = pd.read_csv(fh, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    q = pd.read_csv(qh, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    return feats, q


def _spans_from_mask(mask: pd.Series) -> List[tuple[pd.Timestamp, pd.Timestamp]]:
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if mask.empty:
        return []
    idx = mask.index
    # infer step
    step = pd.Timedelta(hours=1)
    if len(idx) >= 2:
        diffs = (idx[1:] - idx[:-1]).to_series(index=idx[1:])
        med = diffs.median()
        if pd.notna(med) and med > pd.Timedelta(0):
            step = med
    groups = mask.ne(mask.shift()).cumsum()
    spans: List[tuple[pd.Timestamp, pd.Timestamp]] = []
    for _, g in mask[mask].groupby(groups):
        spans.append((g.index[0], g.index[-1] + step))
    return spans


def _plot_series_with_spans(ts_index: pd.DatetimeIndex, price: pd.Series, spans: List[tuple[pd.Timestamp, pd.Timestamp]],
                            out_path: str, title: str, log_price: bool = False,
                            width: int = 1600, height: int = 600, dpi: int = 110) -> str:
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_subplot(111)
    pvals = price.copy()
    if log_price:
        pvals = pvals.mask(~(pvals > 0))
        ax.set_yscale('log')
    ax.plot(ts_index, pvals.values, color='#222', linewidth=1.0, label='Price')
    ymin, ymax = np.nanmin(pvals.values), np.nanmax(pvals.values)
    if not np.isfinite(ymin) or not np.isfinite(ymax) or ymin == ymax:
        ymin, ymax = 0.0, 1.0
    ypad = (ymax - ymin) * 0.05 if ymax > ymin else 0.1
    ax.set_ylim(ymin - ypad, ymax + ypad)
    # yellow spans
    for s, e in spans:
        ax.axvspan(s, e, color='#F2C94C', alpha=0.12, linewidth=0)
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.2)
    ax.set_xlabel('UTC time')
    ax.set_ylabel('Price')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_yellow_compare(snapshot_dir: str, t_from: Optional[str] = None, t_to: Optional[str] = None,
                          include_current_daily: bool = True, log_price: bool = False,
                          width: int = 1600, height: int = 600, dpi: int = 110) -> Tuple[str, str]:
    feats, qh = _read_hourly(snapshot_dir)

    # time filter
    if t_from:
        t0 = pd.to_datetime(t_from, utc=True)
        feats = feats[feats.index >= t0]
        qh = qh[qh.index >= t0]
    if t_to:
        t1 = pd.to_datetime(t_to, utc=True)
        feats = feats[feats.index <= t1]
        qh = qh[qh.index <= t1]
    if feats.empty:
        raise ValueError('No data after filtering; adjust --from/--to')

    # Price series
    price_col = None
    for col in ('Price_Close', 'Price', 'price_close'):
        if col in feats.columns:
            price_col = col
            break
    if price_col is None:
        # pick any price-like
        cand = [c for c in feats.columns if 'price' in c.lower()]
        if cand:
            price_col = cand[0]
    if price_col is None:
        raise ValueError('Price column not found')
    price_h = pd.to_numeric(feats[price_col], errors='coerce')

    # 1) Hour-level event: Sum_hour > Q95_Sum_h
    idx_h = feats.index.intersection(qh.index)
    f_h = feats.reindex(idx_h)
    q_h = qh.reindex(idx_h)
    mask_h = (f_h['Sum_hour'] > q_h['Q95_Sum_h']) & (~q_h['Q95_Sum_h'].isna())
    spans_h = _spans_from_mask(mask_h.fillna(False))
    out_h = os.path.join(snapshot_dir, 'overlay_yellow_hourly.png')
    _plot_series_with_spans(f_h.index, price_h.reindex(idx_h), spans_h, out_h,
                            title='Yellow (Hourly event: Sum_h > Q95_Sum_h)',
                            log_price=log_price, width=width, height=height, dpi=dpi)

    # 2) Daily-level event: Sum_day > Q95_Sum_day
    sum_d = feats['Sum_hour'].resample('1D').sum()
    mean_d = feats['Mean_hour'].resample('1D').apply(lambda s: float(pd.Series(s).astype(float).mean(skipna=True)))
    daily_df = pd.DataFrame({'Sum': sum_d, 'Mean': mean_d})
    q_d = compute_daily_quantiles(daily_df, Windows(quantile_days=155, min_periods=200, risk_zone_count_window_days=7), include_current=include_current_daily)
    mask_d = (daily_df['Sum'] > q_d['Q95_Sum']) & (~q_d['Q95_Sum'].isna())
    # Build daily price (close)
    price_d = price_h.resample('1D').last()
    spans_d = []
    if not mask_d.empty:
        di = mask_d.index
        # expand each day to [day_start, day_start+1D)
        for ts, val in mask_d.items():
            if bool(val):
                spans_d.append((pd.to_datetime(ts), pd.to_datetime(ts) + pd.Timedelta(days=1)))
    out_d = os.path.join(snapshot_dir, 'overlay_yellow_daily.png')
    _plot_series_with_spans(price_d.index, price_d, spans_d, out_d,
                            title=f'Yellow (Daily event: Sum_d > Q95_Sum_d, include_current={include_current_daily})',
                            log_price=log_price, width=width, height=height, dpi=dpi)

    return out_d, out_h


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Render yellow comparison (daily vs hourly) for a snapshot')
    p.add_argument('--snapshot', required=True)
    p.add_argument('--from', dest='t_from')
    p.add_argument('--to', dest='t_to')
    p.add_argument('--log', dest='log_price', action='store_true')
    p.add_argument('--include-current-daily', action='store_true', help='Include current day in daily quantiles (default false)')
    p.add_argument('--width', type=int, default=1600)
    p.add_argument('--height', type=int, default=600)
    p.add_argument('--dpi', type=int, default=110)
    ns = p.parse_args(argv)
    try:
        out_d, out_h = render_yellow_compare(
            ns.snapshot,
            ns.t_from,
            ns.t_to,
            include_current_daily=bool(getattr(ns, 'include_current_daily', False)),
            log_price=bool(getattr(ns, 'log_price', False)),
            width=ns.width,
            height=ns.height,
            dpi=ns.dpi,
        )
        print('daily_overlay:', out_d)
        print('hourly_overlay:', out_h)
        return 0
    except Exception as e:
        print('ERROR:', repr(e))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

