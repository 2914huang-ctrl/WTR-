import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Patch


DEFAULT_START = '2017-08-23'
DEFAULT_END = '2025-08-23'

BLUE_COLOR = '#2F80ED'
RED_COLOR = '#EB5757'
BLUE_ALPHA = 0.72
RED_ALPHA = 0.80
BLUE_RATIO = 0.85
RED_RATIO = 0.80


def load_price(snapshot: Path) -> pd.Series:
    feats = (
        pd.read_csv(snapshot / 'hourly_features.csv', parse_dates=['timestamp_utc'])
        .set_index('timestamp_utc')
        .sort_index()
    )
    for col in ('Price_Close', 'Price', 'price'):
        if col in feats:
            price = pd.to_numeric(feats[col], errors='coerce')
            return price
    raise ValueError('price column not found in hourly_features.csv')


def load_signals(snapshot: Path) -> pd.DataFrame:
    sig = (
        pd.read_csv(snapshot / 'hourly_signals.csv', parse_dates=['timestamp_utc'])
        .set_index('timestamp_utc')
        .sort_index()
    )
    cols = [c for c in ['blue', 'red'] if c in sig.columns]
    return sig[cols].astype(bool)


def subset(series: pd.Series, start: str | None, end: str | None) -> pd.Series:
    out = series
    if start:
        out = out[out.index >= pd.Timestamp(start, tz='UTC')]
    if end:
        out = out[out.index <= pd.Timestamp(end, tz='UTC')]
    return out


def _expand_daily(series: pd.Series | None) -> pd.Series:
    if series is None or series.empty:
        return series
    if not series.any():
        return pd.Series(False, index=series.index)
    flagged = series.index[series].normalize().unique()
    expanded = series.index.normalize().isin(flagged)
    return pd.Series(expanded, index=series.index)


def _prepare_price(price: pd.Series) -> tuple[pd.Series, float]:
    price = price.sort_index()
    positive = price[price > 0]
    if positive.empty:
        raise ValueError('price series has no positive values for log scale')
    tiny = float(positive.min()) * 1e-6
    price = price.clip(lower=tiny)
    return price, tiny


def _prepare_mask(mask: pd.Series | None, index: pd.DatetimeIndex) -> pd.Series:
    if mask is None:
        return pd.Series(False, index=index)
    return mask.reindex(index).fillna(False).astype(bool)


def _fill_vector(ax: plt.Axes,
                 price: pd.Series,
                 mask: pd.Series,
                 color: str,
                 alpha: float,
                 mode: str,
                 ratio: float,
                 zorder: float,
                 ymin_fixed: float,
                 tiny: float) -> tuple[int, int]:
    mask = _prepare_mask(mask, price.index)
    if not mask.any():
        return 0, int(mask.sum())

    expanded = mask.to_numpy()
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
    visible = mask & (thickness > 0)
    return int(visible.sum()), int(mask.sum())


def main() -> None:
    parser = argparse.ArgumentParser(description='Price with red/blue signal bands under the curve')
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--start', default=DEFAULT_START)
    parser.add_argument('--end', default=DEFAULT_END)
    parser.add_argument('--output', default='13_red_blue_overlay_fill_2017-2025.png')
    parser.add_argument('--per-day', action='store_true', help='Fill entire calendar days instead of individual hours')
    parser.add_argument('--fill-mode', choices=['bottom', 'ratio'], default='bottom', help='Fill strategy for blue/red bands')
    parser.add_argument('--blue-ratio', type=float, default=BLUE_RATIO, help='Lower bound ratio for blue when using ratio mode')
    parser.add_argument('--red-ratio', type=float, default=RED_RATIO, help='Lower bound ratio for red when using ratio mode')
    args = parser.parse_args()

    snapshot = Path(args.snapshot)
    price = subset(load_price(snapshot), args.start, args.end)
    price = price.dropna()
    signals = load_signals(snapshot)
    signals = signals.reindex(price.index).fillna(False)

    if args.per_day:
        signals['blue'] = _expand_daily(signals.get('blue'))
        signals['red'] = _expand_daily(signals.get('red'))

    price, tiny = _prepare_price(price)

    fig, ax = plt.subplots(figsize=(18, 6), constrained_layout=True)
    ax.set_facecolor('#0e1117')
    fig.patch.set_facecolor('#0e1117')
    for spine in ax.spines.values():
        spine.set_color('#444')

    ax.plot(price.index, price.values, color='#f1f1f1', linewidth=0.8, label='Price (log)', zorder=5)
    ax.set_yscale('log')
    ax.relim()
    ax.autoscale_view()
    ymin, ymax = ax.get_ylim()
    ymin_fixed = max(ymin, tiny)
    ax.set_ylim(ymin_fixed, ymax)

    blue_mask = signals.get('blue') if 'blue' in signals else None
    red_mask = signals.get('red') if 'red' in signals else None

    visible_blue, total_blue = _fill_vector(
        ax,
        price,
        blue_mask,
        BLUE_COLOR,
        BLUE_ALPHA,
        args.fill_mode,
        args.blue_ratio,
        1.0,
        ymin_fixed,
        tiny,
    )
    visible_red, total_red = _fill_vector(
        ax,
        price,
        red_mask,
        RED_COLOR,
        RED_ALPHA,
        args.fill_mode,
        args.red_ratio,
        1.05,
        ymin_fixed,
        tiny,
    )

    ax.plot(price.index, price.values, color='#f1f1f1', linewidth=0.8, label='Price (log)', zorder=5)

    ax.set_title(f'Red / Blue Signals vs Price ({args.start} -> {args.end})', color='#f5f5f5')
    ax.set_xlabel('UTC time', color='#f5f5f5')
    ax.set_ylabel('Price (log)', color='#f5f5f5')
    ax.tick_params(colors='#cccccc')
    ax.grid(True, linestyle='--', alpha=0.25, color='#444')

    handles = []
    labels = []
    if blue_mask is not None and total_blue:
        handles.append(Patch(color=BLUE_COLOR, alpha=0.7))
        labels.append(f'Primary Penetration Pressure ({visible_blue}/{total_blue} h)')
    if red_mask is not None and total_red:
        handles.append(Patch(color=RED_COLOR, alpha=0.75))
        labels.append(f'Secondary Major Alert ({visible_red}/{total_red} h)')
    if handles:
        legend = ax.legend(handles, labels, facecolor='#141821', edgecolor='#2c3140', labelcolor='#f5f5f5', loc='upper left')
        for patch in legend.get_patches():
            patch.set_edgecolor('none')

    out_path = snapshot / 'figs' / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f'figure: {out_path}')
    if total_blue:
        print(f'blue coverage: {visible_blue}/{total_blue}')
    if total_red:
        print(f'red coverage: {visible_red}/{total_red}')


if __name__ == '__main__':
    main()
