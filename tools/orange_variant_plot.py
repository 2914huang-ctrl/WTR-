from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Dict, List

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLOR_MAP: Dict[str, str] = {
    'D0': '#F2994A',
    'D1': '#2D9CDB',
    'D2': '#27AE60',
    'D3': '#BB6BD9',
}
MARKERS: Dict[str, str] = {
    'D0': 'o',
    'D1': 's',
    'D2': '^',
    'D3': 'D',
}


def _load_price(snapshot: Path) -> pd.Series:
    feats = pd.read_csv(snapshot / 'hourly_features.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    for col in ('Price_Close', 'Price', 'price'):
        if col in feats:
            price = pd.to_numeric(feats[col], errors='coerce')
            return price.where(price > 0)
    raise ValueError('No price column found in hourly_features.csv')


def _load_points(snapshot: Path) -> pd.DataFrame:
    lead_path = snapshot / 'orange_timing_lead.csv'
    if not lead_path.exists():
        raise FileNotFoundError(f'orange_timing_lead.csv not found under {snapshot}')
    df = pd.read_csv(lead_path, parse_dates=['orange_ts_utc', 'peak_ts_utc', 'cluster_start_utc', 'cluster_end_utc', 'orange_day_utc'])
    return df


def _filter_range(price: pd.Series, start: str | None, end: str | None) -> pd.Series:
    out = price
    if start:
        out = out[out.index >= pd.Timestamp(start, tz='UTC')]
    if end:
        out = out[out.index <= pd.Timestamp(end, tz='UTC')]
    return out


def _prepare_mode_points(points: pd.DataFrame, mode: str, start: str | None, end: str | None) -> pd.DataFrame:
    subset = points[points['mode'] == mode].copy()
    if start:
        subset = subset[subset['orange_ts_utc'] >= pd.Timestamp(start, tz='UTC')]
    if end:
        subset = subset[subset['orange_ts_utc'] <= pd.Timestamp(end, tz='UTC')]
    return subset.sort_values('orange_ts_utc')


def plot_single_mode(snapshot: Path, mode: str, price: pd.Series, points: pd.DataFrame, start: str | None, end: str | None, out_name: str) -> Path:
    price_win = _filter_range(price, start, end)
    pts = _prepare_mode_points(points, mode, start, end)

    fig, ax = plt.subplots(figsize=(18, 6), constrained_layout=True)
    ax.set_facecolor('#0e1117'); fig.patch.set_facecolor('#0e1117')
    for spine in ax.spines.values():
        spine.set_color('#444')
    ax.set_yscale('log')
    ax.plot(price_win.index, price_win.values, color='#dddddd', linewidth=0.9, label='Price (log)', zorder=2)

    if not pts.empty:
        price_at_pts = price.reindex(pts['orange_ts_utc'])
        ax.scatter(pts['orange_ts_utc'], price_at_pts, color=COLOR_MAP.get(mode, '#F2994A'), marker=MARKERS.get(mode, 'o'), s=36, label=f'{mode} signal', zorder=5, edgecolor='black', linewidths=0.3)

    span = f"{start or price_win.index.min().date()} to {end or price_win.index.max().date()}"
    title = f'Orange Points - {mode} ({span})'
    ax.set_title(title, color='#f5f5f5')
    ax.set_xlabel('UTC time', color='#f5f5f5')
    ax.set_ylabel('Price (log)', color='#f5f5f5')
    ax.tick_params(colors='#cccccc')
    ax.grid(True, linestyle='--', alpha=0.25, color='#444')
    ax.legend(facecolor='#1b1e27', edgecolor='#444', labelcolor='#f5f5f5')

    out_path = snapshot / 'figs' / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_combined(snapshot: Path, modes: Iterable[str], price: pd.Series, points: pd.DataFrame, start: str | None, end: str | None, out_name: str) -> Path:
    modes = list(dict.fromkeys(modes))
    price_win = _filter_range(price, start, end)
    fig, ax = plt.subplots(figsize=(18, 6), constrained_layout=True)
    ax.set_facecolor('#0e1117'); fig.patch.set_facecolor('#0e1117')
    for spine in ax.spines.values():
        spine.set_color('#444')
    ax.set_yscale('log')
    ax.plot(price_win.index, price_win.values, color='#dddddd', linewidth=0.9, label='Price (log)', zorder=2)

    for mode in modes:
        pts = _prepare_mode_points(points, mode, start, end)
        if pts.empty:
            continue
        price_at_pts = price.reindex(pts['orange_ts_utc'])
        ax.scatter(pts['orange_ts_utc'], price_at_pts, color=COLOR_MAP.get(mode, '#F2994A'), marker=MARKERS.get(mode, 'o'), s=34, label=mode, zorder=5, alpha=0.9, edgecolor='black', linewidths=0.3)

    span = f"{start or price_win.index.min().date()} to {end or price_win.index.max().date()}"
    combo = '/'.join(modes)
    ax.set_title(f'Orange Points Comparison ({combo}) {span}', color='#f5f5f5')
    ax.set_xlabel('UTC time', color='#f5f5f5')
    ax.set_ylabel('Price (log)', color='#f5f5f5')
    ax.tick_params(colors='#cccccc')
    ax.grid(True, linestyle='--', alpha=0.25, color='#444')
    ax.legend(facecolor='#1b1e27', edgecolor='#444', labelcolor='#f5f5f5')

    out_path = snapshot / 'figs' / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def _default_single_names(modes: List[str], suffix: str) -> Dict[str, str]:
    return {mode: f'11_orange_points_{mode}_{suffix}.png' for mode in modes}


def _default_combo_sets(modes: List[str]) -> List[List[str]]:
    combos: List[List[str]] = []
    if {'D0', 'D1'}.issubset(modes):
        combos.append(['D0', 'D1'])
    if {'D1', 'D2', 'D3'}.issubset(modes):
        combos.append(['D1', 'D2', 'D3'])
    return combos


def main() -> None:
    parser = argparse.ArgumentParser(description='Plot orange point overlays for shock variants')
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--modes', nargs='+', default=['D0', 'D1', 'D2', 'D3'])
    parser.add_argument('--start')
    parser.add_argument('--end')
    parser.add_argument('--suffix', default='2017-2025')
    parser.add_argument('--combo', nargs='+', action='append', help='Specify combinations (space separated per entry) to plot together.')
    args = parser.parse_args()

    snapshot = Path(args.snapshot).resolve()
    price = _load_price(snapshot)
    points = _load_points(snapshot)
    modes = [m.upper() for m in args.modes]

    for mode in modes:
        if mode not in points['mode'].unique():
            raise ValueError(f'Mode {mode} not found in orange_timing_lead.csv')

    outputs: List[Path] = []
    single_names = _default_single_names(modes, args.suffix)
    for mode in modes:
        out_name = single_names.get(mode, f'orange_points_{mode}_{args.suffix}.png')
        outputs.append(plot_single_mode(snapshot, mode, price, points, args.start, args.end, out_name))

    combos = args.combo if args.combo else _default_combo_sets(modes)
    if combos:
        for combo in combos:
            combo_modes = [m.upper() for m in combo]
            out_name = f"12_orange_points_{'_'.join(combo_modes)}_{args.suffix}.png"
            outputs.append(plot_combined(snapshot, combo_modes, price, points, args.start, args.end, out_name))

    for path in outputs:
        print(f'figure: {path}')


if __name__ == '__main__':
    main()
