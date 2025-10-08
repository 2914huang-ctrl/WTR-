from __future__ import annotations
import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_orange(snapshot: Path, column: str, label: str, output_name: str, start: str = "2017-08-23", end: str = "2025-08-23") -> Path:
    compare = pd.read_csv(snapshot / "orange_compare.csv", parse_dates=["date_utc"]).set_index("date_utc")
    feats = pd.read_csv(snapshot / "hourly_features.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    price = None
    for col in ("Price_Close", "Price", "price"):
        if col in feats:
            price = pd.to_numeric(feats[col], errors="coerce")
            break
    if price is None:
        raise ValueError("No price column found in hourly_features.csv")
    price = price.where(price > 0)

    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    price = price.loc[(price.index >= start_ts) & (price.index <= end_ts)]
    daily = compare[column].astype(bool).reindex(compare.index).fillna(False)
    daily = daily.loc[(daily.index >= start_ts.normalize()) & (daily.index <= end_ts.normalize())]

    fig, ax = plt.subplots(figsize=(16, 6), constrained_layout=True)
    ax.set_facecolor('#0e1117'); fig.patch.set_facecolor('#0e1117')
    for spine in ax.spines.values():
        spine.set_color('#444')
    ax.set_yscale('log')
    ax.plot(price.index, price.values, color='#dddddd', linewidth=0.9, label='Price (log)', zorder=3)

    for day, flag in daily.items():
        if not flag:
            continue
        day_ts = pd.Timestamp(day)
        if day_ts.tzinfo is None:
            day_ts = day_ts.tz_localize('UTC')
        ax.axvspan(day_ts, day_ts + pd.Timedelta(days=1), color='#F2994A', alpha=0.25, linewidth=0)

    ax.set_title(f"Orange Signal ({label}) {start} → {end}", color='#f5f5f5')
    ax.set_xlabel('UTC time', color='#f5f5f5')
    ax.set_ylabel('Price (log)', color='#f5f5f5')
    ax.tick_params(colors='#cccccc')
    ax.grid(True, linestyle='--', alpha=0.25, color='#444')

    out_path = snapshot / 'figs' / output_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Plot orange variants')
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--native', action='store_true', help='Plot native orange band')
    parser.add_argument('--hagg', action='store_true', help='Plot hourly aggregated orange (current)')
    parser.add_argument('--suffix', default='2017-2025')
    args = parser.parse_args()

    snap = Path(args.snapshot).resolve()
    suffix = args.suffix

    if args.native:
        path = plot_orange(snap, 'orange_d_native', 'daily native', f'09_orange_native_{suffix}.png')
        print(f'native figure: {path}')
    if args.hagg:
        path = plot_orange(snap, 'orange_d_HAgg', 'hourly aggregated', f'10_orange_hagg_{suffix}.png')
        print(f'hagg figure: {path}')
    if not (args.native or args.hagg):
        raise SystemExit('Specify at least --native or --hagg')


if __name__ == '__main__':
    main()
