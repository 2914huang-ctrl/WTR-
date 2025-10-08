from __future__ import annotations
import os
import argparse
import json
from typing import List, Tuple

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


from ..quantiles import compute_count7d_threshold_from_event
from ..params import Windows


SHOCK_MODE = 'hourly'  # Options: 'daily', 'hourly-dedup', 'hourly' (legacy fallback)
BLUE_COLOR = '#2F80ED'
RED_COLOR = '#EB5757'
ORANGE_COLOR = '#FFB347'
PRESSURE_COLOR = '#4DB6AC'
YELLOW_COLOR = '#FFE072'

BLUE_ALPHA = 0.72
RED_ALPHA = 0.80
YELLOW_ALPHA = 0.15
BLUE_RATIO = 0.85
RED_RATIO = 0.80


def _ensure(dirpath: str) -> None:
    os.makedirs(dirpath, exist_ok=True)


def _read_snapshot(snap: str):
    feats = pd.read_csv(os.path.join(snap, 'hourly_features.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    qh = pd.read_csv(os.path.join(snap, 'hourly_quantiles.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    hs = pd.read_csv(os.path.join(snap, 'hourly_signals.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    ds = pd.read_csv(os.path.join(snap, 'daily_signals.csv'), parse_dates=['date_utc']).set_index('date_utc')
    vrep = {}
    vpath = os.path.join(snap, 'validation_report.json')
    if os.path.isfile(vpath):
        with open(vpath, 'r', encoding='utf-8') as f:
            vrep = json.load(f)
    return feats, qh, hs, ds, vrep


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



def _ensure_utc_day(ts: pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize('UTC')
    else:
        t = t.tz_convert('UTC')
    return t.normalize()



def iter_daily_flag_spans(mask: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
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




def _prepare_price_series(price: pd.Series) -> tuple[pd.Series, float]:
    price = price.sort_index()
    positive = price[price > 0]
    if positive.empty:
        raise ValueError('Price series has no positive values for log rendering')
    tiny = float(positive.min()) * 1e-6
    price = price.clip(lower=tiny)
    return price, tiny


def _prepare_hourly_mask(mask: pd.Series | None, index: pd.DatetimeIndex) -> pd.Series:
    if mask is None:
        return pd.Series(False, index=index)
    return mask.reindex(index).fillna(False).astype(bool)


def _fill_vectorized(ax: plt.Axes,
                     price: pd.Series,
                     mask: pd.Series | None,
                     color: str,
                     alpha: float,
                     mode: str,
                     ratio: float,
                     zorder: float,
                     ymin_fixed: float,
                     tiny: float) -> tuple[int, int]:
    series = _prepare_hourly_mask(mask, price.index)
    total = int(series.sum())
    if not series.any():
        return 0, total

    expanded = (series | series.shift(-1, fill_value=False)).to_numpy()
    eps = 1e-9
    baseline = max(ymin_fixed * (1.0 + eps), tiny * (1.0 + eps))
    if mode == 'bottom':
        lower = np.full_like(price.values, baseline)
    else:
        lower = np.maximum(price.values * ratio, baseline)

    ax.fill_between(price.index,
                    lower,
                    price.values,
                    where=expanded,
                    step='post',
                    interpolate=True,
                    color=color,
                    alpha=alpha,
                    zorder=zorder)

    lower_series = pd.Series(lower, index=price.index)
    thickness = price - lower_series
    visible = series & (thickness > 0)
    return int(visible.sum()), total


def compute_daily_shock_points(mask: pd.Series, price: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp) -> List[Tuple[pd.Timestamp, float]]:
    spans = iter_daily_flag_spans(mask, t0, t1)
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


def _save_html_from_png(png_path: str, html_path: str, title: str) -> None:
    rel = os.path.basename(png_path)
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title></head>\n"
    html += f"<body><h3>{title}</h3><img src='{rel}' style='max-width:100%;height:auto;'/></body></html>"
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)

def fig_signals_overlay_v2(feats: pd.DataFrame, qh: pd.DataFrame, hs: pd.DataFrame, ds: pd.DataFrame,
                           t_from: str, t_to: str, out_png: str, out_html: str, fill_mode: str, blue_ratio: float, red_ratio: float) -> dict[str, tuple[int, int]]:
    t0 = pd.to_datetime(t_from, utc=True)
    t1 = pd.to_datetime(t_to, utc=True)
    idx = feats.index[(feats.index >= t0) & (feats.index <= t1)]
    feats = feats.reindex(idx)
    qh = qh.reindex(idx)
    hs = hs.reindex(idx)
    ds = ds.copy()
    _ensure(os.path.dirname(out_png))

    plt.figure(figsize=(16, 6), dpi=110)
    ax = plt.gca()
    bg = '#0e1117'
    fg = '#e6e6e6'
    ax.set_facecolor(bg)
    ax.figure.set_facecolor(bg)
    for spine in ax.spines.values():
        spine.set_color('#444')

    price = None
    for col in ('Price_Close', 'Price', 'price'):
        if col in feats.columns:
            price = pd.to_numeric(feats[col], errors='coerce')
            break
    if price is None:
        raise ValueError('Price column not found for overlay (need Price/Price_Close)')

    price = pd.to_numeric(price, errors='coerce').reindex(idx)
    price = price.dropna()
    price, tiny = _prepare_price_series(price)
    ax.plot(price.index, price.values, color='#dddddd', linewidth=0.8, label='Price', zorder=5)
    ax.set_yscale('log')
    ax.relim()
    ax.autoscale_view()
    ymin, ymax = ax.get_ylim()
    ymin_fixed = max(ymin, tiny)
    ax.set_ylim(ymin_fixed, ymax)

    yellow_spans: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    if 'yellow' in ds.columns and not ds.empty:
        yellow_mask = ds['yellow'].astype(bool)
        yellow_spans = iter_daily_flag_spans(yellow_mask, t0, t1)
        for start, end in yellow_spans:
            ax.axvspan(start, end, color=YELLOW_COLOR, alpha=YELLOW_ALPHA, linewidth=0, zorder=1)

    blue_visible = blue_total = 0
    red_visible = red_total = 0
    if 'blue' in hs.columns:
        blue_visible, blue_total = _fill_vectorized(ax, price, hs['blue'], BLUE_COLOR, BLUE_ALPHA, fill_mode, blue_ratio, 1.0, ymin_fixed, tiny)
    if 'red' in hs.columns:
        red_visible, red_total = _fill_vectorized(ax, price, hs['red'], RED_COLOR, RED_ALPHA, fill_mode, red_ratio, 1.05, ymin_fixed, tiny)

    ax.plot(price.index, price.values, color='#dddddd', linewidth=0.8, label='Price', zorder=5)

    shock_points: List[Tuple[pd.Timestamp, float]] = []
    if SHOCK_MODE == 'daily':
        if 'orange' in ds.columns and not ds.empty:
            orange_mask = ds['orange'].astype(bool)
            shock_points = compute_daily_shock_points(orange_mask, price, t0, t1)
    elif SHOCK_MODE == 'hourly-dedup':
        if 'orange' in hs.columns:
            mask = hs['orange'].reindex(idx).fillna(False)
            spans = _contiguous_spans(mask)
            for start, end in spans:
                window = price[(price.index >= start) & (price.index < end)].dropna()
                if window.empty:
                    continue
                idx_max = window.values.argmax()
                ts = window.index[idx_max]
                shock_points.append((ts, float(window.iloc[idx_max])))
    else:
        if 'orange' in hs.columns:
            mask = hs['orange'].reindex(idx).fillna(False)
            for ts, val in zip(idx[mask], price[mask]):
                if pd.isna(val) or val <= 0:
                    continue
                shock_points.append((ts, float(val)))

    if shock_points:
        xs, ys = zip(*shock_points)
        ax.scatter(xs, ys, s=120, color=ORANGE_COLOR, marker='o', alpha=0.96, edgecolors=bg, linewidths=0.5, zorder=6)
    if 'pressure' in hs.columns:
        mask = hs['pressure'].reindex(idx).fillna(False)
        pres_idx = mask.index[mask]
        pres_vals = price.reindex(pres_idx)
        valid = pres_vals[(pres_vals > 0) & np.isfinite(pres_vals)]
        if not valid.empty:
            ax.scatter(valid.index, valid.values, s=72, color=PRESSURE_COLOR, marker='v', alpha=0.95,
                       edgecolors=bg, linewidths=0.4, zorder=6)

    def _cnt(col: str) -> int:
        return int(hs[col].sum()) if col in hs.columns else 0

    shock_mode_label = {
        'daily': 'Daily-only',
        'hourly-dedup': 'Hourly-dedup',
        'hourly': 'Hourly raw',
    }.get(SHOCK_MODE, SHOCK_MODE)
    orange_plotted = len(shock_points)
    yellow_days_plotted = len(yellow_spans)
    title = (
        f"Signals Overlay ({t0.date()}–{t1.date()}) [Shock:{shock_mode_label}]: "
        f"blue:{_cnt('blue')} red:{_cnt('red')} redA:{_cnt('redA')} redB:{_cnt('redB')} "
        f"orange_plots:{orange_plotted} pressure:{_cnt('pressure')} yellow_days:{yellow_days_plotted}"
    )
    ax.set_title(title, color=fg)
    ax.set_xlabel('UTC time', color=fg)
    ax.tick_params(colors=fg)
    ax.grid(True, linestyle='--', alpha=0.25, color='#444')

    legend_text_blue = f"Primary Penetration Pressure ({blue_visible}/{blue_total} h)" if blue_total else "Primary Penetration Pressure"
    legend_text_red = f"Secondary Major Alert ({red_visible}/{red_total} h)" if red_total else "Secondary Major Alert"
    legend_handles = [
        Patch(facecolor=BLUE_COLOR, alpha=BLUE_ALPHA, label=legend_text_blue),
        Patch(facecolor=RED_COLOR, alpha=RED_ALPHA, label=legend_text_red),
        Patch(facecolor=YELLOW_COLOR, alpha=YELLOW_ALPHA, label='Pressure Accumulation Zone'),
        Line2D([0], [0], marker="o", markersize=7, linestyle="None", markerfacecolor=ORANGE_COLOR,
               markeredgecolor=bg, label='Market Shockwave'),
        Line2D([0], [0], marker=(3, 0, -90), markersize=9, linestyle="None", markerfacecolor=PRESSURE_COLOR, markeredgecolor=bg, label='Fragmented Sell Pressure'),
    ]
    ax.legend(handles=legend_handles, loc='upper left', frameon=True, facecolor='#1b1e27',
              edgecolor='#444', labelcolor=fg, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    _save_html_from_png(out_png, out_html, 'Signals Overlay')
    return {'blue': (blue_visible, blue_total), 'red': (red_visible, red_total)}

def fig_signals_overlay(feats: pd.DataFrame, qh: pd.DataFrame, hs: pd.DataFrame, ds: pd.DataFrame,
                        t_from: str, t_to: str, out_png: str, out_html: str) -> None:
    t0 = pd.to_datetime(t_from, utc=True)
    t1 = pd.to_datetime(t_to, utc=True)
    idx = feats.index[(feats.index >= t0) & (feats.index <= t1)]
    feats = feats.reindex(idx)
    qh = qh.reindex(idx)
    hs = hs.reindex(idx)
    _ensure(os.path.dirname(out_png))

    plt.figure(figsize=(16,6), dpi=110)
    ax = plt.gca()
    # Sum_h and quantiles
    ax.plot(feats.index, feats['Sum_hour'], color='#333', linewidth=0.6, label='Sum_h')
    for col in ['Q92_5_Sum_h','Q95_Sum_h','Q99_Sum_h']:
        if col in qh.columns:
            ax.plot(qh.index, qh[col], linewidth=0.8, label=col)

    # Price on right axis (log)
    price = None
    for c in ('Price_Close','Price','price'):
        if c in feats.columns:
            price = pd.to_numeric(feats[c], errors='coerce')
            break
    if price is not None:
        axp = ax.twinx()
        price = price.reindex(idx)
        price = price.mask(~(price > 0))
        axp.set_yscale('log')
        axp.plot(idx, price.values, color='#111', linewidth=0.8, label='Price')
        axp.set_ylabel('Price (log)')

    # Hour-level bands
    colors = {'blue': BLUE_COLOR, 'red': RED_COLOR, 'orange': ORANGE_COLOR, 'pressure': PRESSURE_COLOR}
    for key in ['blue','orange','pressure','red']:
        if key in hs.columns:
            for s,e in _contiguous_spans(hs[key]):
                ax.axvspan(s, e, color=colors[key], alpha=0.10 if key!='red' else 0.18, linewidth=0)
    # blue_pre (lighter)
    if 'blue_pre' in hs.columns:
        for s,e in _contiguous_spans(hs['blue_pre']):
            ax.axvspan(s, e, color=colors['blue'], alpha=0.05, linewidth=0)
    # redB ticks
    if 'redB' in hs.columns:
        m = hs['redB'].astype(bool)
        ts = m.index[m]
        if len(ts):
            ymax = np.nanmax(feats['Sum_hour'].values)
            ax.vlines(ts, ymax*1.01, ymax*1.03, colors=colors['red'], linewidth=0.6, alpha=0.9)
    # yellow from daily (mapped)
    if 'yellow' in ds.columns:
        day_mask = ds['yellow'].astype(bool)
        y = day_mask.reindex(feats.index.normalize()).fillna(False)
        yellow_mask = pd.Series(y.values, index=feats.index)
        for s,e in _contiguous_spans(yellow_mask):
            ax.axvspan(s, e, color=YELLOW_COLOR, alpha=YELLOW_ALPHA, linewidth=0)

    # Title with counts
    def _cnt(col: str) -> int:
        return int(hs[col].sum()) if col in hs.columns else 0
    yellow_days = int(ds.loc[str(t0.date()):str(t1.date())]['yellow'].sum()) if ('yellow' in ds.columns and not ds.empty) else 0
    title = (
        f"Signals Overlay ({t0.date()}–{t1.date()}): "
        f"blue:{_cnt('blue')} red:{_cnt('red')} redA:{_cnt('redA')} redB:{_cnt('redB')} "
        f"orange:{_cnt('orange')} pressure:{_cnt('pressure')} yellow_days:{yellow_days}"
    )
    ax.set_title(title)
    ax.set_xlabel('UTC time')
    ax.set_ylabel('Sum_h')
    ax.grid(True, linestyle='--', alpha=0.2)
    ax.legend(loc='upper left', ncol=4, fontsize=8)
    plt.tight_layout(); plt.savefig(out_png); plt.close()
    _save_html_from_png(out_png, out_html, 'Signals Overlay')


def fig_yellow_loop(feats: pd.DataFrame, qh: pd.DataFrame, t_from: str, t_to: str, out_png: str, out_html: str) -> None:
    t0 = pd.to_datetime(t_from, utc=True)
    t1 = pd.to_datetime(t_to, utc=True)
    idx = feats.index[(feats.index >= t0) & (feats.index <= t1)]
    feats = feats.reindex(idx)
    qh = qh.reindex(idx)
    event_h = (feats['Sum_hour'] > qh['Q95_Sum_h']).fillna(False)
    event_d = event_h.resample('1D').max()
    win = Windows(quantile_days=155, min_periods=200, risk_zone_count_window_days=7)
    c7d = compute_count7d_threshold_from_event(event_d.astype(float), win, q=0.85)
    tcols = [c for c in c7d.columns if c.endswith('Count7D') and c!='Count7D']
    thr = c7d[tcols[0]] if tcols else pd.Series(index=c7d.index, dtype=float)
    yellow = (c7d['Count7D'] > thr)

    _ensure(os.path.dirname(out_png))
    plt.figure(figsize=(16,6), dpi=110)
    ax = plt.gca()
    ax.plot(event_d.index, event_d.astype(int), label='event_d (any Sum_h>Q95)', color='#555')
    ax.step(c7d.index, c7d['Count7D'], where='post', label='Count7D', color='#1f77b4')
    ax.plot(thr.index, thr, label='Q85_Count7D (shifted)', color='#d62728')
    for d, v in yellow.items():
        if bool(v):
            ts = pd.Timestamp(d)
            if ts.tzinfo is None:
                ts = ts.tz_localize('UTC')
            else:
                ts = ts.tz_convert('UTC')
            ax.axvspan(ts, ts + pd.Timedelta(days=1), color='#F2C94C', alpha=0.2, linewidth=0)
    ax.set_xlim(event_d.index.min(), event_d.index.max())
    ax.set_title('Yellow Daily Loop: event_d, Count7D and shifted Q85')
    ax.set_xlabel('UTC day')
    ax.grid(True, linestyle='--', alpha=0.2)
    ax.legend(loc='upper left')
    plt.tight_layout(); plt.savefig(out_png); plt.close()
    _save_html_from_png(out_png, out_html, 'Yellow Daily Loop')


def update_links(snap: str, figs: List[Tuple[str,str]]) -> None:
    diag = os.path.join(snap, 'diagnosis.md')
    p_snap = snap.replace('\\','/')
    lines: List[str] = []
    lines.append('## Quick Links')
    lines.append(f"[vscode://file/{p_snap}/](vscode://file/{p_snap}/)")
    lines.append(f"[vscode://file/{p_snap}/diagnosis.md](vscode://file/{p_snap}/diagnosis.md)")
    lines.append("")
    for title, base in figs:
        png_vs = f"vscode://file/{p_snap}/figs/{base}.png"
        png_fi = f"file:///{p_snap}/figs/{base}.png".replace(' ', '%20')
        lines.append(f"[{png_vs}]({png_vs})")
        lines.append(f"[{png_fi}]({png_fi})")
        lines.append(f"![{title}](figs/{base}.png)")
        lines.append("")
    for csv in ['redB_spotcheck.csv','quantile_coverage.csv','yellow_view_check.csv','shock_view_check.csv','daily_signals.csv','hourly_signals.csv']:
        path_vs = f"vscode://file/{p_snap}/{csv}"
        path_fi = f"file:///{p_snap}/{csv}"
        lines.append(f"[{path_vs}]({path_vs})")
        lines.append(f"[{path_fi}]({path_fi})")
    lines.append("")
    block = "\n".join(lines) + "\n"
    if os.path.isfile(diag):
        with open(diag, 'r', encoding='utf-8') as f:
            old = f.read()
        if old.startswith('## Quick Links'):
            anchor = '\n# WTR v5 '
            pos = old.find(anchor)
            new = block + (old[pos+1:] if pos != -1 else old)
        else:
            new = block + old
        with open(diag, 'w', encoding='utf-8') as f:
            f.write(new)
    with open(os.path.join(snap, 'index.md'), 'w', encoding='utf-8') as f:
        f.write(block)


def main() -> None:
    ap = argparse.ArgumentParser(description='Make figures and quick links (clean ASCII)')
    ap.add_argument('--snapshot', required=True)
    ap.add_argument('--from', dest='t_from', default='2020-01-01')
    ap.add_argument('--to', dest='t_to', default='2025-08-23')
    ap.add_argument('--overlay-name', dest='overlay_name', default='01_signals_overlay_2020-2025')
    ap.add_argument('--fill-mode', choices=['bottom', 'ratio'], default='bottom', help='Blue/Red fill strategy')
    ap.add_argument('--blue-ratio', type=float, default=BLUE_RATIO, help='Lower bound ratio for blue when using ratio mode')
    ap.add_argument('--red-ratio', type=float, default=RED_RATIO, help='Lower bound ratio for red when using ratio mode')
    ns = ap.parse_args()

    snap = ns.snapshot
    feats, qh, hs, ds, vrep = _read_snapshot(snap)
    figs_dir = os.path.join(snap, 'figs'); _ensure(figs_dir)

    # signals overlay
    fig01_png = os.path.join(figs_dir, f"{ns.overlay_name}.png")
    fig01_html = os.path.join(figs_dir, f"{ns.overlay_name}.html")
    coverage = fig_signals_overlay_v2(feats, qh, hs, ds, ns.t_from, ns.t_to, fig01_png, fig01_html, ns.fill_mode, ns.blue_ratio, ns.red_ratio)
    print(f"overlay coverage blue {coverage['blue'][0]}/{coverage['blue'][1]} red {coverage['red'][0]}/{coverage['red'][1]}")

    # yellow loop
    fig02_png = os.path.join(figs_dir, '02_yellow_daily_loop.png')
    fig02_html = os.path.join(figs_dir, '02_yellow_daily_loop.html')
    fig_yellow_loop(feats, qh, ns.t_from, ns.t_to, fig02_png, fig02_html)

    # redB frequency (optional from redB_spotcheck.csv)
    p = os.path.join(snap, 'redB_spotcheck.csv')
    if os.path.isfile(p):
        df = pd.read_csv(p, parse_dates=['timestamp_utc']).sort_values('timestamp_utc')
        plt.figure(figsize=(12,5), dpi=110)
        ax = plt.gca()
        ax.step(df['timestamp_utc'], df['count14'], where='post', label='count14 (14d)', color='#1f77b4')
        ax.step(df['timestamp_utc'], df['count30'], where='post', label='count30 (30d)', color='#ff7f0e')
        m = df['redB_flag'].astype(bool)
        ax.scatter(df.loc[m,'timestamp_utc'], df.loc[m,'count14'], color='#EB5757', label='redB flag', zorder=5)
        ax.set_title('RedB Frequency Spotcheck'); ax.legend(loc='upper left'); ax.grid(True, linestyle='--', alpha=0.2)
        plt.tight_layout(); plt.savefig(os.path.join(figs_dir,'03_redB_frequency.png')); plt.close()
        _save_html_from_png(os.path.join(figs_dir,'03_redB_frequency.png'), os.path.join(figs_dir,'03_redB_frequency.html'), 'RedB Frequency Spotcheck')

    # coverage (bar)
    p = os.path.join(snap, 'quantile_coverage.csv')
    if os.path.isfile(p):
        df = pd.read_csv(p)
        r95 = df['rate_sum_gt_q95'].iloc[0]
        r92 = df['rate_sum_gt_q92_5'].iloc[0]
        plt.figure(figsize=(6,4), dpi=110)
        ax = plt.gca()
        ax.bar(['Sum>Q95','Sum>Q92.5'], [r95, r92], color=['#C0392B','#2F80ED'])
        ax.set_ylim(0, max(0.1, r92*1.2))
        ax.set_title(f'Quantile Coverage (Q95≈{r95:.4f}, Q92.5≈{r92:.4f})')
        for i,v in enumerate([r95, r92]):
            ax.text(i, v+0.003, f'{v:.4f}', ha='center', va='bottom')
        plt.tight_layout(); plt.savefig(os.path.join(figs_dir,'04_quantile_coverage.png')); plt.close()

    # rates by year (stacked bars)
    if vrep.get('rates_by_year'):
        rates = vrep['rates_by_year']
        years = sorted({int(y) for k in rates for y in rates.get(k,{}).keys()})
        cols = ['red','blue','orange','pressure']
        data = {c: [rates.get(c,{}).get(str(y), 0.0) for y in years] for c in cols}
        bottom = np.zeros(len(years))
        plt.figure(figsize=(12,5), dpi=110)
        ax = plt.gca()
        colors = {'red': RED_COLOR, 'blue': BLUE_COLOR, 'orange': ORANGE_COLOR, 'pressure': PRESSURE_COLOR}
        for c in cols:
            ax.bar(years, data[c], bottom=bottom, label=c, color=colors[c])
            bottom += np.array(data[c])
        ax.set_title('Rates by Year'); ax.set_xlabel('Year'); ax.set_ylabel('Rate'); ax.legend(loc='upper left'); ax.set_xticks(years)
        plt.tight_layout(); plt.savefig(os.path.join(figs_dir,'05_rates_by_year.png')); plt.close()

    # update quick links
    figures = [
        ('Signals Overlay 2020-?025','01_signals_overlay_2020-2025'),
        ('Yellow Daily Loop','02_yellow_daily_loop'),
        ('RedB Frequency Spotcheck','03_redB_frequency'),
        ('Quantile Coverage','04_quantile_coverage'),
        ('Rates by Year','05_rates_by_year'),
    ]
    if ns.overlay_name and ns.overlay_name != '01_signals_overlay_2020-2025':
        figures.insert(1, ('Signals Overlay 2017-?025', ns.overlay_name))
    update_links(snap, figures)
    print('figs:', os.path.join(snap,'figs'))


if __name__ == '__main__':
    main()
