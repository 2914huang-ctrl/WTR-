import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from collections import deque, Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WINDOW14 = pd.Timedelta(days=14)
WINDOW30 = pd.Timedelta(days=30)


def load_data(snapshot: Path):
    sig = pd.read_csv(snapshot / 'hourly_signals.csv', parse_dates=['timestamp_utc']).set_index('timestamp_utc').sort_index()
    return sig


def compute_candidate(sig: pd.DataFrame):
    idx = sig.index
    blue_pre = sig['blue_pre'].astype(bool)
    redA = sig['redA'].astype(bool)
    red_existing = sig['red'].astype(bool)
    redB_existing = sig['redB'].astype(bool)

    hours_14 = deque()
    hours_30 = deque()
    days_14 = Counter()
    days_30 = Counter()

    candidate_redB = []
    candidate_blue = []
    candidate_red = []

    baseline_counts_14 = []
    baseline_counts_30 = []
    day_counts_14 = []
    day_counts_30 = []
    include_current_possible = []
    earliest_gap_14 = []
    earliest_gap_30 = []

    for ts, bp, rA in zip(idx, blue_pre, redA):
        while hours_14 and hours_14[0] <= ts - WINDOW14:
            old_ts = hours_14.popleft()
            old_day = old_ts.normalize()
            days_14[old_day] -= 1
            if days_14[old_day] <= 0:
                del days_14[old_day]
        while hours_30 and hours_30[0] <= ts - WINDOW30:
            old_ts = hours_30.popleft()
            old_day = old_ts.normalize()
            days_30[old_day] -= 1
            if days_30[old_day] <= 0:
                del days_30[old_day]

        baseline_counts_14.append(len(hours_14))
        baseline_counts_30.append(len(hours_30))
        day_counts_14.append(len(days_14))
        day_counts_30.append(len(days_30))

        if hours_14:
            earliest_gap_14.append((ts - hours_14[0]).total_seconds() / 3600.0)
        else:
            earliest_gap_14.append(np.nan)
        if hours_30:
            earliest_gap_30.append((ts - hours_30[0]).total_seconds() / 3600.0)
        else:
            earliest_gap_30.append(np.nan)

        inc14 = len(days_14)
        inc30 = len(days_30)
        if bp and not rA:
            norm = ts.normalize()
            if norm not in days_14:
                inc14 += 1
            if norm not in days_30:
                inc30 += 1
        include_current_possible.append((inc14, inc30))

        if rA:
            candidate_redB.append(False)
            candidate_red.append(True)
            candidate_blue.append(False)
            continue
        if not bp:
            candidate_redB.append(False)
            candidate_red.append(False)
            candidate_blue.append(False)
            continue

        day14 = len(days_14)
        day30 = len(days_30)
        redB_flag = (day14 >= 2) or (day30 >= 4)
        candidate_redB.append(redB_flag)
        candidate_red.append(redB_flag)
        candidate_blue.append(not redB_flag)

        if not redB_flag:
            hours_14.append(ts)
            hours_30.append(ts)
            day = ts.normalize()
            days_14[day] += 1
            days_30[day] += 1

    out = pd.DataFrame({
        'red_existing': red_existing.values,
        'redB_existing': redB_existing.values,
        'candidate_red': candidate_red,
        'candidate_redB': candidate_redB,
        'candidate_blue': candidate_blue,
        'baseline_count14': baseline_counts_14,
        'baseline_count30': baseline_counts_30,
        'candidate_daycount14': day_counts_14,
        'candidate_daycount30': day_counts_30,
        'include_current_daycount14': [t[0] for t in include_current_possible],
        'include_current_daycount30': [t[1] for t in include_current_possible],
        'earliest_gap14_hours': earliest_gap_14,
        'earliest_gap30_hours': earliest_gap_30,
        'blue_pre': blue_pre.values,
        'redA': redA.values,
    }, index=idx)
    return out


def classify_diffs(df):
    reasons = []
    for ts, row in df.iterrows():
        if row['red_existing'] == row['candidate_red']:
            reasons.append('match')
            continue

        bp = row['baseline_count14']
        b30 = row['baseline_count30']
        d14 = row['candidate_daycount14']
        d30 = row['candidate_daycount30']
        ic14 = row['include_current_daycount14']
        ic30 = row['include_current_daycount30']
        blue_pre = row['blue_pre']

        if (row['red_existing'] and not row['candidate_red'] and not blue_pre) or \
           (row['candidate_red'] and not row['red_existing'] and not blue_pre):
            reasons.append('object_mismatch')
            continue

        if row['red_existing'] and not row['candidate_red']:
            if (ic14 >= 2) or (ic30 >= 4):
                reasons.append('include_current')
            elif (bp >= 2 or b30 >= 4) and not (d14 >= 2 or d30 >= 4):
                reasons.append('hour_vs_day')
            elif (not np.isnan(row['earliest_gap14_hours']) and abs(row['earliest_gap14_hours'] - WINDOW14.total_seconds()/3600.0) < 1.5) or \
                 (not np.isnan(row['earliest_gap30_hours']) and abs(row['earliest_gap30_hours'] - WINDOW30.total_seconds()/3600.0) < 1.5):
                reasons.append('boundary_offbyone')
            else:
                reasons.append('other')
        elif (not row['red_existing']) and row['candidate_red']:
            if (d14 >= 2 or d30 >= 4) and not (bp >= 2 or b30 >= 4):
                reasons.append('hour_vs_day')
            else:
                reasons.append('other')
        else:
            reasons.append('other')

    df['reason'] = reasons
    return df


def compute_share_by_year(df):
    years = df.index.year
    base = df['red_existing']
    cand = df['candidate_red']
    res = pd.DataFrame({
        'red_share_existing': base.groupby(years).mean(),
        'red_share_candidate': cand.groupby(years).mean()
    })
    return res


def make_plots(df, share, out_dir: Path):
    mismatch = df[df['reason'] != 'match']
    counts = mismatch['reason'].value_counts()
    if not counts.empty:
        fig, ax = plt.subplots(figsize=(5, 5))
        counts.plot(kind='pie', ax=ax, autopct='%1.1f%%', startangle=90)
        ax.set_ylabel('')
        ax.set_title('Red mismatch causes')
        fig.savefig(out_dir / 'red_ratio_cause_pie.png', dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    share.plot(ax=ax, marker='o')
    ax.set_title('Red share by year (existing vs candidate)')
    ax.set_xlabel('Year')
    ax.set_ylabel('Red share')
    ax.grid(True, linestyle='--', alpha=0.4)
    fig.savefig(out_dir / 'red_share_trend.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Red ratio diagnostics')
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--out-dir')
    args = parser.parse_args()

    snapshot = Path(args.snapshot)
    out_dir = Path(args.out_dir) if args.out_dir else snapshot / 'diagnostics'
    out_dir.mkdir(parents=True, exist_ok=True)

    sig = load_data(snapshot)
    df = compute_candidate(sig)
    df = classify_diffs(df)

    audit_path = out_dir / 'red_ratio_audit.csv'
    df.to_csv(audit_path, index_label='timestamp_utc')

    share = compute_share_by_year(df)
    share_path = out_dir / 'red_share_by_year.csv'
    share.to_csv(share_path, index_label='year')

    make_plots(df, share, out_dir)

    print(f'audit: {audit_path}')
    print(f'share: {share_path}')
    print(f'plots: {out_dir / "red_ratio_cause_pie.png"}, {out_dir / "red_share_trend.png"}')


if __name__ == '__main__':
    main()
