from __future__ import annotations
import argparse
import os
from typing import Optional

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _read_hourly(snapshot_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    fh = os.path.join(snapshot_dir, 'hourly_features.csv')
    sh = os.path.join(snapshot_dir, 'hourly_signals.csv')
    if not os.path.isfile(fh) or not os.path.isfile(sh):
        raise FileNotFoundError('hourly_features.csv or hourly_signals.csv not found in snapshot dir')
    feats = pd.read_csv(fh, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    sigs = pd.read_csv(sh, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    # Normalize boolean columns in signals
    for c in sigs.columns:
        if sigs[c].dtype != bool:
            sigs[c] = (
                sigs[c]
                .astype(str)
                .str.lower()
                .map({'true': True, 'false': False, '1': True, '0': False})
                .fillna(False)
                .astype(bool)
            )
    return feats, sigs


def _contiguous_spans(mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if mask.empty:
        return []
    idx = mask.index
    step = pd.Timedelta(hours=1)
    if len(idx) >= 2:
        diffs = (idx[1:] - idx[:-1]).to_series(index=idx[1:])
        med = diffs.median()
        if pd.notna(med) and med > pd.Timedelta(0):
            step = med
    groups = mask.ne(mask.shift()).cumsum()
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for _, g in mask[mask].groupby(groups):
        start = g.index[0]
        end = g.index[-1] + step
        spans.append((start, end))
    return spans


def render_overlay(
    snapshot_dir: str,
    out_path: Optional[str] = None,
    t_from: Optional[str] = None,
    t_to: Optional[str] = None,
    width: int = 1600,
    height: int = 600,
    dpi: int = 110,
    log_price: bool = False,
    show_blue_pre: bool = False,
    mark_redB: bool = False,
    use_bands: bool = False,
) -> str:
    feats, sigs = _read_hourly(snapshot_dir)

    # Time filter (UTC)
    t0_req = None
    if t_from:
        t0_req = pd.to_datetime(t_from, utc=True)
        feats = feats[feats.index >= t0_req]
        sigs = sigs[sigs.index >= t0_req]
    if t_to:
        t1 = pd.to_datetime(t_to, utc=True)
        feats = feats[feats.index <= t1]
        sigs = sigs[sigs.index <= t1]

    if feats.empty or sigs.empty:
        raise ValueError('No data after filtering; adjust --from/--to or verify snapshot content')

    # Price series
    price = None
    for col in ('Price_Close', 'Price_Close'.lower(), 'Price'):
        if col in feats.columns:
            price = pd.to_numeric(feats[col], errors='coerce')
            break
    if price is None:
        # fallback: try any price-like column
        cand = [c for c in feats.columns if 'price' in c.lower()]
        if cand:
            price = pd.to_numeric(feats[cand[0]], errors='coerce')
    if price is None:
        raise ValueError('Price column not found in hourly_features.csv')

    # Colors and layers
    colors = {
        'blue': '#2F80ED',
        'red': '#EB5757',
        'orange': '#F2994A',
        'yellow': '#F2C94C',
        'pressure': '#6FCF97',
    }

    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_subplot(111)

    # Prepare price (log-scale safe)
    pvals = price.copy()
    if log_price:
        pvals = pvals.mask(~(pvals > 0))
        ax.set_yscale('log')

    # Draw price
    ax.plot(pvals.index, pvals.values, color='#222', linewidth=1.0, label='Price')
    ymin, ymax = np.nanmin(pvals.values), np.nanmax(pvals.values)
    if not np.isfinite(ymin) or not np.isfinite(ymax) or ymin == ymax:
        ymin, ymax = 0.0, 1.0
    ypad = (ymax - ymin) * 0.05 if ymax > ymin else 0.1
    ax.set_ylim(ymin - ypad, ymax + ypad)

    # Background layers (order matters): blue -> yellow -> red
    # Default: prefer precise hourly columns; only use *_band when explicitly requested
    if use_bands:
        blue_col = 'blue_band' if 'blue_band' in sigs.columns else ('blue' if 'blue' in sigs.columns else None)
        yellow_col = 'yellow_band' if 'yellow_band' in sigs.columns else ('yellow' if 'yellow' in sigs.columns else None)
        red_col = 'red_band' if 'red_band' in sigs.columns else ('red' if 'red' in sigs.columns else None)
    else:
        blue_col = 'blue' if 'blue' in sigs.columns else ('blue_band' if 'blue_band' in sigs.columns else None)
        yellow_col = 'yellow' if 'yellow' in sigs.columns else ('yellow_band' if 'yellow_band' in sigs.columns else None)
        red_col = 'red' if 'red' in sigs.columns else ('red_band' if 'red_band' in sigs.columns else None)
    if blue_col:
        for s, e in _contiguous_spans(sigs[blue_col]):
            ax.axvspan(s, e, color=colors['blue'], alpha=0.12, linewidth=0)
    if show_blue_pre and 'blue_pre' in sigs:
        for s, e in _contiguous_spans(sigs['blue_pre']):
            ax.axvspan(s, e, color=colors['blue'], alpha=0.06, linewidth=0)
    if yellow_col:
        for s, e in _contiguous_spans(sigs[yellow_col]):
            ax.axvspan(s, e, color=colors['yellow'], alpha=0.10, linewidth=0)
    # Red covers blue
    if red_col:
        for s, e in _contiguous_spans(sigs[red_col]):
            ax.axvspan(s, e, color=colors['red'], alpha=0.18, linewidth=0)

    # Point markers: orange & pressure (on price)
    if 'orange' in sigs:
        m = sigs['orange']
        ax.scatter(pvals.index[m], pvals[m], s=12, color=colors['orange'], marker='o', alpha=0.9, label='orange')
    if 'pressure' in sigs:
        m = sigs['pressure']
        ax.scatter(pvals.index[m], pvals[m], s=18, color=colors['pressure'], marker='^', alpha=0.9, label='pressure')
    if mark_redB and 'redB' in sigs:
        m = sigs['redB']
        if m.any():
            ytop = np.nanmax(pvals.values)
            ax.vlines(pvals.index[m], ytop, ytop, colors=colors['red'], linewidth=0.8, alpha=0.9)

    # Legend (counts)
    def _cnt(col: str) -> int:
        if use_bands:
            band = f"{col}_band"
            if band in sigs:
                return int(sigs[band].sum())
        if col in sigs:
            return int(sigs[col].sum())
        band = f"{col}_band"
        return int(sigs[band].sum()) if band in sigs else 0
    lbl = (
        f"blue:{_cnt('blue')} red:{_cnt('red')} redA:{_cnt('redA')} redB:{_cnt('redB')} "
        f"orange:{_cnt('orange')} yellow:{_cnt('yellow')} pressure:{_cnt('pressure')}"
    )
    ax.set_title(f"WTR v5 Signals Overlay | {lbl}")
    ax.grid(True, linestyle='--', alpha=0.2)
    ax.set_xlabel('UTC time')
    ax.set_ylabel('Price')

    # Output
    # 强制输出前的数据完整性检查（小时级）：
    # 1) 索引有序且非空
    if feats.index.empty or not feats.index.is_monotonic_increasing:
        raise AssertionError('overlay: hourly_features index is empty or not monotonic increasing')
    if sigs.index.empty or not sigs.index.is_monotonic_increasing:
        raise AssertionError('overlay: hourly_signals index is empty or not monotonic increasing')
    # 1.1) 若指定了起始时间，首个时间戳必须严格等于请求起始（而非晚于起始）
    if t0_req is not None:
        first_f = feats.index[0]
        first_s = sigs.index[0]
        if first_f != t0_req or first_s != t0_req:
            raise AssertionError(
                f"overlay: first timestamp != requested start; requested={t0_req}, features_first={first_f}, signals_first={first_s}"
            )
    # 2) 主要信号至少出现过一次（避免“全零”导致的错误图）
    core_cols = [c for c in ['blue','red','redA','redB','orange','yellow','pressure'] if c in sigs.columns]
    total_hits = sum(int(sigs[c].sum()) for c in core_cols)
    if total_hits == 0:
        raise AssertionError('overlay: no core signals present in the selected range; please verify params/pipeline')
    # 3) 足量数据点（至少 7 天×24h）
    if len(feats) < 7*24 or len(sigs) < 7*24:
        raise AssertionError('overlay: insufficient hourly points (< 7 days); expand time window or verify snapshot')

    if out_path is None:
        out_path = os.path.join(snapshot_dir, 'overlay.png')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description='Render overlay chart from a snapshot directory')
    p.add_argument('--snapshot', required=True, help='Path to outputs/<asset>/<q_snapshot_id> directory')
    p.add_argument('--out', help='Output PNG path (default: <snapshot>/overlay.png)')
    p.add_argument('--from', dest='t_from', help='Start time (UTC), e.g., 2024-01-01')
    p.add_argument('--to', dest='t_to', help='End time (UTC), e.g., 2024-06-30')
    p.add_argument('--width', type=int, default=1600)
    p.add_argument('--height', type=int, default=600)
    p.add_argument('--dpi', type=int, default=110)
    p.add_argument('--log', dest='log_price', action='store_true', help='Use log scale for price axis')
    p.add_argument('--show-blue-pre', action='store_true', help='Render pre-blue as lighter overlay')
    p.add_argument('--mark-redB', action='store_true', help='Mark redB days with top ticks')
    p.add_argument('--use-bands', action='store_true', help='Prefer daily band columns (*_band) for overlays')
    ns = p.parse_args(argv)

    try:
        out = render_overlay(
            ns.snapshot,
            ns.out,
            ns.t_from,
            ns.t_to,
            ns.width,
            ns.height,
            ns.dpi,
            log_price=bool(getattr(ns, 'log_price', False)),
            show_blue_pre=bool(getattr(ns, 'show_blue_pre', False)),
            mark_redB=bool(getattr(ns, 'mark_redB', False)),
            use_bands=bool(getattr(ns, 'use_bands', False)),
        )
        print('overlay:', out)
        return 0
    except Exception as e:
        print('ERROR:', repr(e))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
