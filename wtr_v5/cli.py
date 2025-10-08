from __future__ import annotations
import argparse
import sys
from .params import ParamSet
from .orchestrator2 import run_pipeline
from .conformance import _resolve_snapshot_dir  # reuse resolver
import os
import pandas as pd
from .config import load_params_from_yaml
from .conformance import run_checks
from .diff_gate import compare_dirs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog='wtr_v5', description='WTR v5 pipeline runner')
    sub = p.add_subparsers(dest='cmd', required=True)

    runp = sub.add_parser('run', help='Run end-to-end pipeline')
    runp.add_argument('--data-path', required=True, help='Path to BTC_transfers_volume_to_exchanges.csv')
    runp.add_argument('--out-dir', required=True, help='Directory to write outputs')
    runp.add_argument('--asset', default='BTC', help='Asset symbol (default: BTC)')
    runp.add_argument('--param-version', default='1.0.0', help='Param version tag')
    runp.add_argument('--config', help='YAML config to override params (optional)')
    runp.add_argument('--docs-dir', help='Docs directory for spec_hash (optional)')
    runp.add_argument('--signal-mode', default=None, help='Signal mode: daily_map (default) or hour_native')
    runp.add_argument('--quantiles-include-current', action='store_true', help='Use current period in quantiles (default)')
    runp.add_argument('--quantiles-exclude-current', action='store_true', help='Exclude current period (shift) in quantiles')
    runp.add_argument('--daily-mean-mode', default=None, help='Daily mean: unweighted or weighted')

    checkp = sub.add_parser('check', help='Run conformance/invariant checks on outputs')
    checkp.add_argument('--out-dir', required=True, help='Directory containing outputs from run')

    diffp = sub.add_parser('diff', help='Non‑Interference Gate: compare baseline vs candidate snapshot')
    diffp.add_argument('--baseline', required=True, help='Baseline snapshot directory (contains daily_signals.csv)')
    diffp.add_argument('--candidate', required=True, help='Candidate snapshot directory')
    diffp.add_argument('--allow-columns', default='', help='Comma-separated columns allowed to differ (e.g., redB)')

    statsp = sub.add_parser('stats', help='Summarize signal densities from latest snapshot (or given)')
    statsp.add_argument('--out-dir', required=True, help='Outputs root or a snapshot dir')
    statsp.add_argument('--quantile-check', action='store_true', help='Compute exceed-rate diagnostics vs quantiles')
    statsp.add_argument('--by-year-deep', action='store_true', help='Print by-year base rates, signal rates, missing rates, and redB feasibility hints')

    ns = p.parse_args(argv)

    if ns.cmd == 'run':
        params = ParamSet(asset=ns.asset, param_version=ns.param_version)
        if ns.config:
            params = load_params_from_yaml(ns.config)
        # CLI flags override config if provided
        if ns.signal_mode:
            params = ParamSet(
                asset=params.asset,
                param_version=params.param_version,
                windows=params.windows,
                thresholds=params.thresholds,
                freq=params.freq,
                signal_mode=ns.signal_mode,
                quantiles_include_current=params.quantiles_include_current if not ns.quantiles_exclude_current else False,
                daily_mean_mode=ns.daily_mean_mode or params.daily_mean_mode,
            )
        else:
            # still honor include/exclude flags even if mode not set
            if ns.quantiles_exclude_current:
                params = ParamSet(
                    asset=params.asset,
                    param_version=params.param_version,
                    windows=params.windows,
                    thresholds=params.thresholds,
                    freq=params.freq,
                    signal_mode=params.signal_mode,
                    quantiles_include_current=False,
                    daily_mean_mode=ns.daily_mean_mode or params.daily_mean_mode,
                )
            elif ns.daily_mean_mode:
                params = ParamSet(
                    asset=params.asset,
                    param_version=params.param_version,
                    windows=params.windows,
                    thresholds=params.thresholds,
                    freq=params.freq,
                    signal_mode=params.signal_mode,
                    quantiles_include_current=params.quantiles_include_current,
                    daily_mean_mode=ns.daily_mean_mode,
                )
        paths = run_pipeline(ns.data_path, ns.out_dir, params, docs_dir=ns.docs_dir)
        for k, v in paths.items():
            print(f"{k}: {v}")
        return 0
    if ns.cmd == 'check':
        ok = run_checks(ns.out_dir)
        print('Conformance:', 'PASS' if ok else 'FAIL')
        return 0 if ok else 2
    if ns.cmd == 'diff':
        allow = [s.strip() for s in ns.allow_columns.split(',') if s.strip()]
        ok = compare_dirs(ns.baseline, ns.candidate, allow)
        print('Diff Gate:', 'PASS' if ok else 'FAIL')
        return 0 if ok else 3

    if ns.cmd == 'stats':
        snap = _resolve_snapshot_dir(ns.out_dir)
        day = pd.read_csv(os.path.join(snap, 'daily_signals.csv'), parse_dates=['date_utc']).set_index('date_utc')
        # overall counts
        cols = [c for c in day.columns if day[c].dtype == 'bool']
        overall = {c: int(day[c].sum()) for c in cols}
        print('Overall true counts:', overall)
        # per-year counts for key columns
        key_cols = [c for c in ['blue','red','redA','redB','orange','yellow','pressure'] if c in day.columns]
        year_idx = day.index.year
        by_year = {}
        for c in key_cols:
            by_year[c] = day.groupby(year_idx)[c].sum().astype(int).to_dict()
        print('By-year true counts:', by_year)

        if ns.quantile_check:
            # Prefer daily quantile diagnostics; fallback to hourly if daily file is absent
            feats = pd.read_csv(os.path.join(snap, 'hourly_features.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
            daily_q_csv = os.path.join(snap, 'daily_quantiles.csv')
            if os.path.isfile(daily_q_csv):
                # daily aggregates vs daily quantiles
                sum_day = feats['Sum_hour'].resample('1D').sum()
                mean_day = feats['Mean_hour'].resample('1D').apply(lambda s: float(pd.Series(s).astype(float).mean(skipna=True)))
                daily = pd.DataFrame({'Sum': sum_day, 'Mean': mean_day})
                q = pd.read_csv(daily_q_csv, parse_dates=['date_utc']).set_index('date_utc')
                idx = daily.index.intersection(q.index)
                daily = daily.reindex(idx)
                q = q.reindex(idx)
                m = (~q[['Q92_5_Sum','Q70_Mean']].isna().any(axis=1)) & (~daily[['Sum','Mean']].isna().any(axis=1))
                sum_exceed = (daily['Sum'] > q['Q92_5_Sum']) & m
                mean_below = (daily['Mean'] <= q['Q70_Mean']) & m
                joint = sum_exceed & mean_below
                denom = int(m.sum()) if int(m.sum()) else 1
                print('Quantile exceed diagnostics:', {
                    'days_considered': int(m.sum()),
                    'sum>Q92.5(rate)': float(sum_exceed.sum() / denom),
                    'mean<=Q70(rate)': float(mean_below.sum() / denom),
                    'both(rate)': float(joint.sum() / denom),
                })
            else:
                # hourly features vs hourly quantiles
                hq_csv = os.path.join(snap, 'hourly_quantiles.csv')
                qh = pd.read_csv(hq_csv, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
                idx = feats.index.intersection(qh.index)
                feats = feats.reindex(idx)
                qh = qh.reindex(idx)
                m = (~qh[['Q92_5_Sum_h','Q70_Mean_h']].isna().any(axis=1)) & (~feats[['Sum_hour','Mean_hour']].isna().any(axis=1))
                sum_exceed = (feats['Sum_hour'] > qh['Q92_5_Sum_h']) & m
                mean_below = (feats['Mean_hour'] <= qh['Q70_Mean_h']) & m
                joint = sum_exceed & mean_below
                denom = int(m.sum()) if int(m.sum()) else 1
                print('Quantile exceed diagnostics (hourly):', {
                    'hours_considered': int(m.sum()),
                    'sum_h>Q92.5(rate)': float(sum_exceed.sum() / denom),
                    'mean_h<=Q70(rate)': float(mean_below.sum() / denom),
                    'both(rate)': float(joint.sum() / denom),
                })
        if ns.by_year_deep:
            # Deep by-year diagnostics
            feats = pd.read_csv(os.path.join(snap, 'hourly_features.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
            sum_day = feats['Sum_hour'].resample('1D').sum()
            mean_day = feats['Mean_hour'].resample('1D').apply(lambda s: float(pd.Series(s).astype(float).mean(skipna=True)))
            # Weighted daily mean as a comparator: Sum_day / TransferCount_day
            tc_day = feats['TransferCount_hour'].resample('1D').sum()
            with pd.option_context('mode.use_inf_as_na', True):
                mean_day_weighted = (sum_day / tc_day).where(tc_day > 0)
            daily = pd.DataFrame({'Sum': sum_day, 'Mean': mean_day, 'Mean_w': mean_day_weighted}).reindex(day.index)

            dq_csv = os.path.join(snap, 'daily_quantiles.csv')
            yr = day.index.year
            if os.path.isfile(dq_csv):
                q = pd.read_csv(dq_csv, parse_dates=['date_utc']).set_index('date_utc')
                q = q.reindex(day.index)
                def _rate(s: pd.Series) -> pd.Series:
                    return s.groupby(yr).mean()
                base_rates = pd.DataFrame({
                    'sum>Q92.5': _rate(daily['Sum'] > q['Q92_5_Sum']),
                    'mean<=Q70': _rate(daily['Mean'] <= q['Q70_Mean']),
                    'both': _rate(((daily['Sum'] > q['Q92_5_Sum']) & (daily['Mean'] <= q['Q70_Mean']))),
                })
            else:
                # Hourly base rates by year (share of hours with both conditions)
                hq_csv = os.path.join(snap, 'hourly_quantiles.csv')
                qh = pd.read_csv(hq_csv, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
                feats = pd.read_csv(os.path.join(snap, 'hourly_features.csv'), parse_dates=['timestamp_utc']).set_index('timestamp_utc')
                idx = feats.index.intersection(qh.index)
                feats = feats.reindex(idx)
                qh = qh.reindex(idx)
                m = (~qh[['Q92_5_Sum_h','Q70_Mean_h']].isna().any(axis=1)) & (~feats[['Sum_hour','Mean_hour']].isna().any(axis=1))
                both_h = ((feats['Sum_hour'] > qh['Q92_5_Sum_h']) & (feats['Mean_hour'] <= qh['Q70_Mean_h']) & m).astype(float)
                base_rates = both_h.groupby(both_h.index.year).mean().to_frame('both')

            def _rate(s: pd.Series) -> pd.Series:
                return s.groupby(yr).mean()

            base_rates = pd.DataFrame({
                'sum>Q92.5': _rate(daily['Sum'] > q['Q92_5_Sum']),
                'mean<=Q70': _rate(daily['Mean'] <= q['Q70_Mean']),
                'both': _rate(((daily['Sum'] > q['Q92_5_Sum']) & (daily['Mean'] <= q['Q70_Mean']))),
            })
            # Signal share of days per year
            sig_cols = [c for c in ['blue','red','redA','redB','orange','yellow','pressure'] if c in day.columns]
            sig_rates = {c: day[c].groupby(yr).mean() for c in sig_cols}
            # Missingness
            mean_nan = daily['Mean'].isna().groupby(yr).mean()
            mean_w_nan = daily['Mean_w'].isna().groupby(yr).mean()
            # Weighted-vs-unweighted drift (yearly medians)
            mw = daily['Mean_w']
            drift = pd.DataFrame({
                'median_mean': daily['Mean'].groupby(yr).median(),
                'median_mean_w': mw.groupby(yr).median(),
            })
            # redB feasibility approximation via blue_pre daily probability p_year
            if 'blue_pre' in day.columns:
                p_year = day['blue_pre'].groupby(yr).mean().fillna(0.0)
                # Expected P(X>=k) for Binomial(n,p) with small p; provide n=14,k=2 and n=30,k=4
                from math import comb
                def tail_prob(n: int, k: int, p: float) -> float:
                    s = 0.0
                    for i in range(k, n+1):
                        s += comb(n, i) * (p**i) * ((1-p)**(n-i))
                    return float(s)
                probs = {year: {
                    'P_14_ge2': tail_prob(14, 2, float(p)),
                    'P_30_ge4': tail_prob(30, 4, float(p)),
                } for year, p in p_year.items()}
                print('blue_pre daily rate by year:', p_year.to_dict())
                print('redB feasibility (approx):', probs)

            print('Base rates by year:', {k: float(v) for k, v in base_rates['both'].dropna().items()})
            # Print compact dicts for readability
            print('Signals share by year:', {c: {int(y): float(r) for y, r in s.dropna().items()} for c, s in sig_rates.items()})
            print('Mean NaN rate by year:', {int(y): float(r) for y, r in mean_nan.dropna().items()})
            print('Mean_w NaN rate by year:', {int(y): float(r) for y, r in mean_w_nan.dropna().items()})
            print('Median Mean vs Mean_w:', {int(y): {'mean': float(drift.loc[y, 'median_mean']), 'mean_w': float(drift.loc[y, 'median_mean_w'])} for y in drift.dropna().index.unique()})

        return 0

    return 1


if __name__ == '__main__':
    raise SystemExit(main())
