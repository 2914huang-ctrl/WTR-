import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pandas import Timedelta

DEFAULT_START = '2017-08-23'
DEFAULT_END = '2025-08-23'


def load_price(snapshot: Path) -> pd.Series:
    feats = pd.read_csv(snapshot / 'hourly_features.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc').sort_index()
    for col in ('Price_Close', 'Price', 'price'):
        if col in feats:
            price = pd.to_numeric(feats[col], errors='coerce')
            return price.where(price > 0)
    raise ValueError('price column not found in hourly_features.csv')


def load_signals(snapshot: Path) -> pd.DataFrame:
    sig = pd.read_csv(snapshot / 'hourly_signals.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc').sort_index()
    cols = [c for c in ['red', 'blue', 'blue_pre'] if c in sig.columns]
    return sig[cols].astype(bool)


def subset(series: pd.Series, start: str | None, end: str | None) -> pd.Series:
    out = series
    if start:
        out = out[out.index >= pd.Timestamp(start, tz='UTC')]
    if end:
        out = out[out.index <= pd.Timestamp(end, tz='UTC')]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Plot price with red/blue signals (bars)')
    ap.add_argument('--snapshot', required=True)
    ap.add_argument('--start', default=DEFAULT_START)
    ap.add_argument('--end', default=DEFAULT_END)
    ap.add_argument('--output', default='13_red_blue_bars_2017-2025.png')
    args = ap.parse_args()

    snapshot = Path(args.snapshot)
    price = subset(load_price(snapshot), args.start, args.end)
    signals = load_signals(snapshot).reindex(price.index).fillna(False)

    red_idx = signals.index[signals['red']] if 'red' in signals else []
    blue_idx = signals.index[signals['blue']] if 'blue' in signals else []
    blue_pre_idx = signals.index[signals['blue_pre']] if 'blue_pre' in signals else []

    fig, ax = plt.subplots(figsize=(18, 6), constrained_layout=True)
    ax.set_facecolor('#0e1117')
    fig.patch.set_facecolor('#0e1117')
    for spine in ax.spines.values():
        spine.set_color('#444')

    ax.set_yscale('log')
    ax.plot(price.index, price.values, color='#dddddd', linewidth=0.9, label='Price (log)', zorder=1)

    hour = Timedelta(hours=1)
    for ts in blue_pre_idx:
        ax.axvspan(ts, ts + hour, color='#2F80ED', alpha=0.08, linewidth=0, zorder=2)
    for ts in blue_idx:
        ax.axvspan(ts, ts + hour, color='#2F80ED', alpha=0.25, linewidth=0, zorder=3)
    for ts in red_idx:
        ax.axvspan(ts, ts + hour, color='#EB5757', alpha=0.35, linewidth=0, zorder=4)

    ax.set_title(f'Red / Blue Signals vs Price ({args.start} -> {args.end})', color='#f5f5f5')
    ax.set_xlabel('UTC time', color='#f5f5f5')
    ax.set_ylabel('Price (log)', color='#f5f5f5')
    ax.tick_params(colors='#cccccc')
    ax.grid(True, linestyle='--', alpha=0.25, color='#444')

    handles = [plt.Rectangle((0, 0), 1, 1, color='#2F80ED', alpha=0.25),
               plt.Rectangle((0, 0), 1, 1, color='#EB5757', alpha=0.35)]
    labels = ['Blue final (baseline)', 'Red upgraded']
    if 'blue_pre' in signals:
        handles.insert(0, plt.Rectangle((0, 0), 1, 1, color='#2F80ED', alpha=0.08))
        labels.insert(0, 'Blue pre (raw trigger)')
    ax.legend(handles, labels, facecolor='#1b1e27', edgecolor='#444', labelcolor='#f5f5f5')

    out_path = snapshot / 'figs' / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f'figure: {out_path}')


if __name__ == '__main__':
    main()
