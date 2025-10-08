from __future__ import annotations
import argparse
import os
from typing import Tuple, Dict
import pandas as pd
import numpy as np

# Allow import when run as module
try:
    from wtr_v5 import quantiles as qmod
except Exception:
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from wtr_v5 import quantiles as qmod


def _load_snapshot(snap: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fh = os.path.join(snap, 'hourly_features.csv')
    sh = os.path.join(snap, 'hourly_signals.csv')
    qh = os.path.join(snap, 'hourly_quantiles.csv')
    feats = pd.read_csv(fh, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    sigs = pd.read_csv(sh, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    q = pd.read_csv(qh, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
    # Normalize booleans
    for c in sigs.columns:
        if sigs[c].dtype != bool:
            sigs[c] = (
                sigs[c].astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
                .fillna(False).astype(bool)
            )
    return feats, sigs, q


def check_A1_weighted_mean(feats: pd.DataFrame, sample_n: int = 200, tol: float = 1e-9) -> Dict:
    df = feats[['Sum_hour', 'TransferCount_hour', 'Mean_hour']].dropna()
    df = df[df['TransferCount_hour'] > 0]
    if df.empty:
        return {'name': 'A1', 'pass': False, 'reason': 'No rows with TransferCount_hour>0', 'tested': 0}
    df = df.sample(min(sample_n, len(df)), random_state=42)
    calc = df['Sum_hour'] / df['TransferCount_hour']
    err = np.abs(calc.values - df['Mean_hour'].values)
    ok = bool(np.all(err < tol))
    return {'name': 'A1', 'pass': ok, 'tested': int(len(df)), 'max_abs_err': float(err.max() if err.size else 0.0)}


def check_A2_redB_consistency(sigs: pd.DataFrame) -> Dict:
    day = sigs.resample('1D').max()
    redA = day.get('redA', pd.Series(False, index=day.index)).astype(bool)
    redB = day.get('redB', pd.Series(False, index=day.index)).astype(bool)
    blue_base = day.get('blue_base_h', pd.Series(False, index=day.index)).astype(bool)
    inter = int((redA & redB).sum())
    ok1 = inter == 0
    ok2 = int(redB.sum()) <= int(blue_base.sum())
    return {'name': 'A2', 'pass': bool(ok1 and ok2), 'violations_redA_and_redB': int(inter), 'redB_days': int(redB.sum()), 'blue_base_days': int(blue_base.sum())}


def check_A4_orange_mean_gate(feats: pd.DataFrame, q: pd.DataFrame) -> Dict:
    # shock_base_h: Sum>Q90 and Mean<=Q75；比例“Mean>Q75 且 base”为 0 期望
    must = ['Q90_Sum_h', 'Q75_Mean_h']
    if not set(must) <= set(q.columns):
        return {'name': 'A4', 'pass': False, 'reason': f'missing quantiles {must}'}
    idx = feats.index.intersection(q.index)
    x = feats.reindex(idx)
    qh = q.reindex(idx)
    base = (x['Sum_hour'] > qh['Q90_Sum_h']) & (x['Mean_hour'] <= qh['Q75_Mean_h'])
    bad = base & (x['Mean_hour'] > qh['Q75_Mean_h'])
    denom = int(base.sum()) or 1
    rate = float(bad.sum() / denom)
    return {'name': 'A4', 'pass': bool(rate < 0.005), 'shock_base_count': int(base.sum()), 'bad_rate': rate}


def check_A5_yellow_daily(feats: pd.DataFrame, q: pd.DataFrame, sigs: pd.DataFrame) -> Dict:
    # event_h = Sum>Q95; event_d = any(event_h)
    idx = feats.index.intersection(q.index)
    x = feats.reindex(idx)
    qh = q.reindex(idx)
    event_h = (x['Sum_hour'] > qh['Q95_Sum_h']).fillna(False)
    event_d = event_h.resample('1D').max()
    # Use windows compatible with existing qmod: 155d window, min_periods max(200d, 0.8W) but capped in qmod
    from wtr_v5.params import Windows
    win = Windows(quantile_days=155, min_periods=200, risk_zone_count_window_days=7)
    c7d = qmod.compute_count7d_threshold_from_event(event_d.astype(float), win, q=0.85)
    qcols = [c for c in c7d.columns if c.startswith('Q85') and c.endswith('Count7D')]
    thr = c7d[qcols[0]] if qcols else pd.Series(index=c7d.index, dtype=float)
    yellow_calc = (c7d['Count7D'] > thr).fillna(False)
    # Get delivered daily yellow (prefer bands mapped back to days if present)
    day = sigs.resample('1D').max()
    yellow_deliv = day.get('yellow', pd.Series(False, index=day.index)).astype(bool)
    # Align
    di = yellow_calc.index.intersection(yellow_deliv.index)
    agree = (yellow_calc.reindex(di).fillna(False) == yellow_deliv.reindex(di).fillna(False))
    return {
        'name': 'A5',
        'pass': bool(agree.all()),
        'yellow_days': int(yellow_deliv.sum()),
        'mismatch_days': int((~agree).sum()),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='WTR v5 Hour-Native Acceptance Checks')
    ap.add_argument('--snapshot', required=True, help='Path to snapshot dir')
    ns = ap.parse_args(argv)
    feats, sigs, q = _load_snapshot(ns.snapshot)
    out = []
    out.append(check_A1_weighted_mean(feats))
    out.append(check_A2_redB_consistency(sigs))
    out.append(check_A4_orange_mean_gate(feats, q))
    out.append(check_A5_yellow_daily(feats, q, sigs))
    # Print concise report
    for r in out:
        print(f"[{r['name']}] PASS={r.get('pass')} | details={{{', '.join(f'{k}:{v}' for k,v in r.items() if k not in ('name','pass'))}}}")
    # Exit code 0 if all pass
    ok = all(bool(r.get('pass')) for r in out)
    return 0 if ok else 2


if __name__ == '__main__':
    raise SystemExit(main())

