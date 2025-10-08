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

from ..quantiles import compute_count7d_threshold_from_event
from ..params import Windows


def _ensure(dirpath: str) -> None:
    os.makedirs(dirpath, exist_ok=True)


def _read_snapshot(snap: str):
    feats = pd.read_csv(os.path.join(snap, 'hourly_features.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    qh = pd.read_csv(os.path.join(snap, 'hourly_quantiles.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    hs = pd.read_csv(os.path.join(snap, 'hourly_signals.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    ds = pd.read_csv(os.path.join(snap, 'daily_signals.csv'), parse_dates=['date_utc']).set_index('date_utc')
    with open(os.path.join(snap, 'validation_report.json'), 'r', encoding='utf-8') as f:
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


def _save_html_from_png(png_path: str, html_path: str, title: str) -> None:
    rel = os.path.basename(png_path)
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>{title}</title></head>
<body><h3>{title}</h3><img src='{rel}' style='max-width:100%;height:auto;'/></body></html>"""
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)


def fig01_signals(snap: str, feats: pd.DataFrame, qh: pd.DataFrame, hs: pd.DataFrame, ds: pd.DataFrame, t0: str, t1: str, out_png: str, out_html: str) -> None:
    t0 = pd.to_datetime(t0, utc=True)
    t1 = pd.to_datetime(t1, utc=True)
    idx = feats.index[(feats.index >= t0) & (feats.index <= t1)]
    feats = feats.reindex(idx)
    qh = qh.reindex(idx)
    hs = hs.reindex(idx)
    _ensure(os.path.dirname(out_png))
    plt.figure(figsize=(16,6), dpi=110)
    ax = plt.gca()
    # Left axis: Sum_h + quantile lines
    ax.plot(feats.index, feats['Sum_hour'], color='#333', linewidth=0.6, label='Sum_h')
    for col, c in [('Q92_5_Sum_h','#2F80ED'), ('Q95_Sum_h','#F39C12'), ('Q99_Sum_h','#C0392B')]:
        if col in qh.columns:
            ax.plot(qh.index, qh[col], linewidth=0.9, label=col)
    # Right axis: Price (log)
    price = None
    for c in ('Price_Close','Price','price','Price_Close'.lower()):
        if c in feats.columns:
            price = pd.to_numeric(feats[c], errors='coerce')
            break
    if price is None:
        price_cols = [c for c in feats.columns if 'price' in c.lower()]
        if price_cols:
            price = pd.to_numeric(feats[price_cols[0]], errors='coerce')
    if price is not None:
        axp = ax.twinx()
        pvals = price.reindex(idx)
        pvals = pvals.mask(~(pvals > 0))
        axp.set_yscale('log')
        axp.plot(idx, pvals.values, color='#111', linewidth=0.9, label='Price')
        axp.set_ylabel('Price (log)')

    # spans for signals (hour-level)
    colors = {'blue':'#2F80ED', 'red':'#EB5757', 'orange':'#F2994A', 'pressure':'#6FCF97'}
    for key in ['blue','orange','pressure','red']:
        if key in hs.columns:
            for s,e in _contiguous_spans(hs[key]):
                ax.axvspan(s, e, color=colors[key], alpha=0.10 if key!='red' else 0.18, linewidth=0)
    # blue_pre（更淡）
    if 'blue_pre' in hs.columns:
        for s,e in _contiguous_spans(hs['blue_pre']):
            ax.axvspan(s, e, color=colors['blue'], alpha=0.05, linewidth=0)
    # redB 标注（顶端小竖线�?    if 'redB' in hs.columns:
        m = hs['redB'].astype(bool)
        ts = m.index[m]
        if len(ts):
            ymax = np.nanmax(feats['Sum_hour'].values)
            ax.vlines(ts, ymax*1.01, ymax*1.03, colors=colors['red'], linewidth=0.6, alpha=0.9)
    # yellow（日事件法，�?daily_signals 映射为小时遮罩）
    yellow_mask = None
    if 'yellow' in ds.columns:
        day_mask = ds['yellow'].astype(bool)
        y = day_mask.reindex(feats.index.normalize()).fillna(False)
        yellow_mask = pd.Series(y.values, index=feats.index)
        for s,e in _contiguous_spans(yellow_mask):
            ax.axvspan(s, e, color='#F2C94C', alpha=0.10, linewidth=0)
    ax.set_xlim(idx.min(), idx.max())
    # counts summary
    def _cnt(col: str) -> int:
        return int(hs[col].sum()) if col in hs.columns else 0
    yellow_days = int(ds.loc[str(t0):str(t1)]['yellow'].sum()) if ('yellow' in ds.columns and not ds.empty) else 0
    title = (
        f"Signals Overlay ({t0}–{t1.split('T')[0]}): "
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


def fig02_yellow_daily_loop(snap: str, feats: pd.DataFrame, qh: pd.DataFrame, ds: pd.DataFrame, t0: str, t1: str, out_png: str, out_html: str) -> None:
    t0 = pd.to_datetime(t0, utc=True)
    t1 = pd.to_datetime(t1, utc=True)
    idx = feats.index[(feats.index >= t0) & (feats.index <= t1)]
    feats = feats.reindex(idx)
    qh = qh.reindex(idx)
    # build daily loop per whitepaper
    event_h = (feats['Sum_hour'] > qh['Q95_Sum_h']).fillna(False)
    event_d = event_h.resample('1D').max()
    win = Windows(quantile_days=155, min_periods=200, risk_zone_count_window_days=7)
    c7d = compute_count7d_threshold_from_event(event_d.astype(float), win, q=0.85)
    tcols = [c for c in c7d.columns if c.endswith('Count7D') and c!='Count7D']
    thr = c7d[tcols[0]] if tcols else pd.Series(index=c7d.index, dtype=float)
    yellow = (c7d['Count7D'] > thr)
    # plot
    _ensure(os.path.dirname(out_png))
    plt.figure(figsize=(16,6), dpi=110)
    ax = plt.gca()
    ax.plot(event_d.index, event_d.astype(int), label='event_d (any Sum_h>Q95)', color='#555')
    ax.step(c7d.index, c7d['Count7D'], where='post', label='Count7D', color='#1f77b4')
    ax.plot(thr.index, thr, label='Q85_Count7D (shifted)', color='#d62728')
    # highlight yellow days
    for d, v in yellow.items():
        if bool(v):
            ts = pd.Timestamp(d)
            if ts.tzinfo is None:
                ts = ts.tz_localize('UTC')
            else:
                ts = ts.tz_convert('UTC')
            ax.axvspan(ts, ts + pd.Timedelta(days=1), color='#F2C94C', alpha=0.2, linewidth=0)
    ax.set_xlim(event_d.index.min(), event_d.index.max())
    ax.set_title('Yellow Daily Loop: event_d, Count7D and shifted Q85 (whitepaper)')
    ax.set_xlabel('UTC day')
    ax.grid(True, linestyle='--', alpha=0.2)
    ax.legend(loc='upper left')
    plt.tight_layout(); plt.savefig(out_png); plt.close()
    _save_html_from_png(out_png, out_html, 'Yellow Daily Loop')


def fig03_redb_frequency(snap: str, out_png: str, out_html: str) -> None:
    p = os.path.join(snap, 'redB_spotcheck.csv')
    if not os.path.isfile(p):
        return
    df = pd.read_csv(p, parse_dates=['timestamp_utc'])
    df = df.sort_values('timestamp_utc')
    _ensure(os.path.dirname(out_png))
    plt.figure(figsize=(12,5), dpi=110)
    ax = plt.gca()
    ax.step(df['timestamp_utc'], df['count14'], where='post', label='count14 (14d)', color='#1f77b4')
    ax.step(df['timestamp_utc'], df['count30'], where='post', label='count30 (30d)', color='#ff7f0e')
    # markers for redB_flag
    mask = df['redB_flag'].astype(bool)
    ax.scatter(df.loc[mask,'timestamp_utc'], df.loc[mask,'count14'], color='#EB5757', label='redB flag', zorder=5)
    ax.set_title('RedB Frequency Spotcheck (counts on blue_final_h history; no current)')
    ax.set_xlabel('UTC time'); ax.grid(True, linestyle='--', alpha=0.2); ax.legend(loc='upper left')
    plt.tight_layout(); plt.savefig(out_png); plt.close()
    _save_html_from_png(out_png, out_html, 'RedB Frequency Spotcheck')


def fig04_coverage(snap: str, out_png: str) -> None:
    p = os.path.join(snap, 'quantile_coverage.csv')
    if not os.path.isfile(p):
        return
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
    plt.tight_layout(); plt.savefig(out_png); plt.close()


def fig05_rates_by_year(snap: str, vrep: dict, out_png: str) -> None:
    rates = vrep.get('rates_by_year', {})
    years = sorted({int(y) for k in rates for y in rates.get(k,{}).keys()})
    if not years:
        return
    cols = ['red','blue','orange','pressure']
    data = {c: [rates.get(c,{}).get(str(y), 0.0) for y in years] for c in cols}
    bottom = np.zeros(len(years))
    plt.figure(figsize=(12,5), dpi=110)
    ax = plt.gca()
    colors = {'red':'#EB5757','blue':'#2F80ED','orange':'#F2994A','pressure':'#6FCF97'}
    for c in cols:
        ax.bar(years, data[c], bottom=bottom, label=c, color=colors[c])
        bottom += np.array(data[c])
    ax.set_title('Rates by Year (red/blue/orange/pressure)')
    ax.set_xlabel('Year'); ax.set_ylabel('Rate'); ax.legend(loc='upper left')
    ax.set_xticks(years)
    plt.tight_layout(); plt.savefig(out_png); plt.close()


def update_links(snap: str, figs: List[Tuple[str,str]]) -> None:
    """Insert Quick Links with plain VS Code/file URIs that appear as blue clickable text.

    - 显示文本即为完整路径（vscode://file �?file:///），避免“灰色”不可点的问题�?    - �?diagnosis.md 已包�?Quick Links，则整体替换为最新版本�?    """
    diag = os.path.join(snap, 'diagnosis.md')
    p_snap = snap.replace('\\','/')

    lines: List[str] = []
    lines.append('## Quick Links')
    # Snapshot + diagnosis (文本=路径本身)
    lines.append(f"[vscode://file/{p_snap}/](vscode://file/{p_snap}/)")
    lines.append(f"[vscode://file/{p_snap}/diagnosis.md](vscode://file/{p_snap}/diagnosis.md)")
    lines.append("")
    # Figures: 展示两种协议，文本即路径
    for title, base in figs:
        png_vs = f"vscode://file/{p_snap}/figs/{base}.png"
        html_vs = f"vscode://file/{p_snap}/figs/{base}.html"
        png_fi = f"file:///{p_snap}/figs/{base}.png".replace(' ', '%20')
        html_fi = f"file:///{p_snap}/figs/{base}.html".replace(' ', '%20')
        lines.append(f"[{png_vs}]({png_vs})")
        lines.append(f"[{png_fi}]({png_fi})")
        # 仍保留一张内�?PNG 便于 Markdown 预览直观查看
        lines.append(f"![{title}](figs/{base}.png)")
        lines.append("")
    # CSV quick links（文�?路径�?    for csv in ['redB_spotcheck.csv','quantile_coverage.csv','daily_signals.csv','hourly_signals.csv']:
        path_vs = f"vscode://file/{p_snap}/{csv}"
        path_fi = f"file:///{p_snap}/{csv}"
        lines.append(f"[{path_vs}]({path_vs})")
        lines.append(f"[{path_fi}]({path_fi})")
    lines.append("")

    block = "\n".join(lines) + "\n"

    # 写入 diagnosis.md：若已有 Quick Links，替换；否则插入到文件顶�?    if os.path.isfile(diag):
        with open(diag, 'r', encoding='utf-8') as f:
            old = f.read()
        if old.startswith('## Quick Links'):
            # 替换到正文起始（# WTR v5 小时信号 ...�?            anchor = '\n# WTR v5 '
            pos = old.find(anchor)
            if pos != -1:
                new = block + old[pos+1:]  # +1 去掉前导换行
            else:
                new = block + old
        else:
            new = block + old
        with open(diag, 'w', encoding='utf-8') as f:
            f.write(new)

    # index.md 覆盖为纯链接清单
    with open(os.path.join(snap, 'index.md'), 'w', encoding='utf-8') as f:
        f.write(block)

    # �?P0 段落下插入黄区缩略图�?CSV 证据（若未插入过�?    try:
        with open(diag, 'r', encoding='utf-8') as f:
            txt = f.read()
        anchor = '## P0 '
        if anchor in txt and 'figs/02_yellow_daily_loop.png' not in txt:
            thumb = f"\n![Yellow Loop](figs/02_yellow_daily_loop.png)\n\n[vscode://file/{p_snap}/daily_signals.csv](vscode://file/{p_snap}/daily_signals.csv)\n\n"
            parts = txt.split(anchor, 1)
            txt = parts[0] + anchor + thumb + parts[1]
            with open(diag, 'w', encoding='utf-8') as f:
                f.write(txt)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description='Make figures and quick links for snapshot')
    ap.add_argument('--snapshot', required=True)
    ap.add_argument('--from', dest='t_from', default='2020-01-01')
    ap.add_argument('--to', dest='t_to', default='2025-08-23')
    ap.add_argument('--overlay-name', dest='overlay_name', default='01_signals_overlay_2020-2025', help='Base filename for signals overlay (no extension)')
    ns = ap.parse_args()

    snap = ns.snapshot
    feats, qh, hs, ds, vrep = _read_snapshot(snap)
    figs_dir = os.path.join(snap, 'figs'); _ensure(figs_dir)

    # 01 signals overlay (dynamic name by --overlay-name)
    fig01_png = os.path.join(figs_dir, f"{ns.overlay_name}.png")
    fig01_html = os.path.join(figs_dir, f"{ns.overlay_name}.html")
    fig01_signals(snap, feats, qh, hs, ds, ns.t_from, ns.t_to, fig01_png, fig01_html)

    # 02 yellow loop
    fig02_png = os.path.join(figs_dir, '02_yellow_daily_loop.png')
    fig02_html = os.path.join(figs_dir, '02_yellow_daily_loop.html')
    fig02_yellow_daily_loop(snap, feats, qh, ds, ns.t_from, ns.t_to, fig02_png, fig02_html)

    # 03 redB frequency
    fig03_png = os.path.join(figs_dir, '03_redB_frequency.png')
    fig03_html = os.path.join(figs_dir, '03_redB_frequency.html')
    fig03_redb_frequency(snap, fig03_png, fig03_html)

    # 04 coverage
    fig04_png = os.path.join(figs_dir, '04_quantile_coverage.png')
    fig04_coverage(snap, fig04_png)

    # 05 rates by year
    fig05_png = os.path.join(figs_dir, '05_rates_by_year.png')
    fig05_rates_by_year(snap, vrep, fig05_png)

    # quick links
    figures = [
        ('Signals Overlay'),
        ('Yellow Daily Loop','02_yellow_daily_loop'),
        ('RedB Frequency Spotcheck','03_redB_frequency'),
        ('Quantile Coverage','04_quantile_coverage'),
        ('Rates by Year','05_rates_by_year'),
    ]
    # Also include the newly generated overlay if it differs from default
    if ns.overlay_name and ns.overlay_name != '01_signals_overlay_2020-2025':
        figures.insert(1, ('Signals Overlay', ns.overlay_name))
    update_links(snap, figures)

    print('figs:', figs_dir)


if __name__ == '__main__':
    main()
