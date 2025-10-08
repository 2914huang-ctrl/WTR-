import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_START = '2017-08-23'
DEFAULT_END = '2025-08-23'


def load_price(snapshot: Path) -> pd.Series:
    feats = pd.read_csv(snapshot / 'hourly_features.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc').sort_index()
    for col in ('Price_Close', 'Price', 'price'):
        if col in feats:
            price = pd.to_numeric(feats[col], errors='coerce')
            return price.where(price > 0)
    raise ValueError('price column not found')


def load_signals(snapshot: Path) -> pd.DataFrame:
    sig = pd.read_csv(snapshot / 'hourly_signals.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc').sort_index()
    cols = [c for c in ['blue_pre', 'blue', 'red'] if c in sig.columns]
    return sig[cols].astype(bool)


def subset(series: pd.Series, start: str | None, end: str | None) -> pd.Series:
    out = series
    if start:
        out = out[out.index >= pd.Timestamp(start, tz='UTC')]
    if end:
        out = out[out.index <= pd.Timestamp(end, tz='UTC')]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Price + red/blue signal panel plot')
    ap.add_argument('--snapshot', required=True)
    ap.add_argument('--start', default=DEFAULT_START)
    ap.add_argument('--end', default=DEFAULT_END)
    ap.add_argument('--output', default='14_red_blue_panel_2017-2025.png')
    args = ap.parse_args()

    snapshot = Path(args.snapshot)
    price = subset(load_price(snapshot), args.start, args.end)
    signals = load_signals(snapshot).reindex(price.index).fillna(False)

    idx = price.index

    fig, (ax_price, ax_sig) = plt.subplots(2, 1, figsize=(18, 8), sharex=True, constrained_layout=True,
                                           gridspec_kw={'height_ratios': [3, 1]})
    # Price axis
    ax_price.set_facecolor('#0e1117')
    fig.patch.set_facecolor('#0e1117')
    for spine in ax_price.spines.values():
        spine.set_color('#444')
    ax_price.set_yscale('log')
    ax_price.plot(idx, price.values, color='#dddddd', linewidth=0.9, label='Price (log)')
    ax_price.set_ylabel('Price (log)', color='#f5f5f5')
    ax_price.tick_params(colors='#cccccc')
    ax_price.grid(True, linestyle='--', alpha=0.2, color='#444')
    ax_price.legend(facecolor='#1b1e27', edgecolor='#444', labelcolor='#f5f5f5')

    # Signal axis
    ax_sig.set_facecolor('#0e1117')
    for spine in ax_sig.spines.values():
        spine.set_color('#444')
    ax_sig.set_ylim(-0.1, 3.1)
    ax_sig.set_yticks([0.5, 1.5, 2.5])
    labels = []
    if 'blue_pre' in signals:
        ax_sig.fill_between(idx, 0.0, 1.0, where=signals['blue_pre'], step='post', color='#2F80ED', alpha=0.12)
        labels.append(('Blue pre (raw trigger)', '#2F80ED', 0.12))
    if 'blue' in signals:
        ax_sig.fill_between(idx, 1.05, 2.05, where=signals['blue'], step='post', color='#2F80ED', alpha=0.35)
        labels.append(('Blue final (baseline)', '#2F80ED', 0.35))
    if 'red' in signals:
        ax_sig.fill_between(idx, 2.1, 3.1, where=signals['red'], step='post', color='#EB5757', alpha=0.45)
        labels.append(('Red upgraded', '#EB5757', 0.45))
    ax_sig.set_yticklabels(['blue_pre', 'blue', 'red'], color='#f5f5f5')
    ax_sig.tick_params(colors='#cccccc')
    ax_sig.grid(True, linestyle='--', alpha=0.2, color='#444')
    ax_sig.set_xlabel('UTC time', color='#f5f5f5')

    if labels:
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=a) for _, c, a in labels]
        ax_sig.legend(handles, [name for name, _, _ in labels], facecolor='#1b1e27', edgecolor='#444', labelcolor='#f5f5f5', loc='upper left')

    ax_price.set_title(f'Red / Blue Signals (hourly) vs Price ({args.start} -> {args.end})', color='#f5f5f5')

    out_path = snapshot / 'figs' / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f'figure: {out_path}')


if __name__ == '__main__':
    main()
