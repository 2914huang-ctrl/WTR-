import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_START = '2017-08-23'
DEFAULT_END = '2025-08-23'

COLORS = {
    'blue_pre': '#70A6FF',
    'blue': '#2F80ED',
    'red': '#EB5757'
}
ALPHAS = {
    'blue_pre': 0.35,
    'blue': 0.7,
    'red': 0.75
}
LEVELS = {
    'blue_pre': 0.2,
    'blue': 0.6,
    'red': 1.0
}
LABELS = {
    'blue_pre': 'Blue pre (raw trigger)',
    'blue': 'Blue final',
    'red': 'Red upgraded'
}


def load_price(snapshot: Path) -> pd.Series:
    feats = pd.read_csv(snapshot / 'hourly_features.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc').sort_index()
    for col in ('Price_Close', 'Price', 'price'):
        if col in feats:
            price = pd.to_numeric(feats[col], errors='coerce')
            return price.where(price > 0)
    raise ValueError('price column not found in hourly_features.csv')


def load_signals(snapshot: Path) -> pd.DataFrame:
    sig = pd.read_csv(snapshot / 'hourly_signals.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc').sort_index()
    cols = [c for c in ['blue_pre', 'blue', 'red'] if c in sig.columns]
    if not cols:
        raise ValueError('expected blue/red columns missing in hourly_signals.csv')
    return sig[cols].astype(bool)


def subset(series: pd.Series, start: str | None, end: str | None) -> pd.Series:
    out = series
    if start:
        out = out[out.index >= pd.Timestamp(start, tz='UTC')]
    if end:
        out = out[out.index <= pd.Timestamp(end, tz='UTC')]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Price with full blue/red signal coverage')
    ap.add_argument('--snapshot', required=True)
    ap.add_argument('--start', default=DEFAULT_START)
    ap.add_argument('--end', default=DEFAULT_END)
    ap.add_argument('--output', default='15_red_blue_full_2017-2025.png')
    args = ap.parse_args()

    snapshot = Path(args.snapshot)
    price = subset(load_price(snapshot), args.start, args.end)
    signals = load_signals(snapshot).reindex(price.index).fillna(False)

    fig, (ax_price, ax_sig) = plt.subplots(2, 1, figsize=(18, 9), sharex=True,
                                           gridspec_kw={'height_ratios': [3, 1]}, constrained_layout=True)

    # Price axis
    ax_price.set_facecolor('#0e1117')
    fig.patch.set_facecolor('#0e1117')
    for spine in ax_price.spines.values():
        spine.set_color('#444')
    ax_price.set_yscale('log')
    ax_price.plot(price.index, price.values, color='#dddddd', linewidth=0.9, label='Price (log)')
    ax_price.set_ylabel('Price (log)', color='#f5f5f5')
    ax_price.tick_params(colors='#cccccc')
    ax_price.grid(True, linestyle='--', alpha=0.25, color='#444')
    ax_price.legend(facecolor='#1b1e27', edgecolor='#444', labelcolor='#f5f5f5')

    # Signal coverage axis (filled bands across full width for visibility)
    ax_sig.set_facecolor('#0e1117')
    for spine in ax_sig.spines.values():
        spine.set_color('#444')
    ax_sig.set_ylim(0, 1.15)
    ax_sig.tick_params(left=False, labelleft=False, colors='#cccccc')
    ax_sig.grid(True, linestyle='--', alpha=0.2, color='#444')
    ax_sig.set_xlabel('UTC time', color='#f5f5f5')

    # draw each signal type as horizontal band across entire axis height for every hour where True
    for col in ['blue_pre', 'blue', 'red']:
        if col not in signals:
            continue
        mask = signals[col]
        if not mask.any():
            continue
        y0 = LEVELS[col] - 0.18
        y1 = LEVELS[col] + 0.18
        ax_sig.fill_between(mask.index, y0, y1, where=mask, step='post', color=COLORS[col], alpha=ALPHAS[col])

    # legend summarising counts
    legend_handles = []
    legend_labels = []
    for col in ['blue_pre', 'blue', 'red']:
        if col in signals:
            total = int(signals[col].sum())
            handle = plt.Rectangle((0, 0), 1, 1, color=COLORS[col], alpha=ALPHAS[col])
            legend_handles.append(handle)
            legend_labels.append(f"{LABELS[col]} (hours={total})")
    if legend_handles:
        ax_sig.legend(legend_handles, legend_labels, loc='upper left', facecolor='#1b1e27', edgecolor='#444', labelcolor='#f5f5f5')

    ax_price.set_title(f'Red / Blue Signals (full coverage) vs Price ({args.start} -> {args.end})', color='#f5f5f5')

    out_path = snapshot / 'figs' / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f'figure: {out_path}')


if __name__ == '__main__':
    main()
