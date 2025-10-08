from __future__ import annotations
import os
import glob
import json
from pathlib import Path
import pandas as pd


def _is_snapshot_dir(p: str) -> bool:
    return (
        os.path.isfile(os.path.join(p, 'daily_signals.csv'))
        and os.path.isfile(os.path.join(p, 'meta.json'))
    )


def _resolve_snapshot_dir(path: str) -> str:
    # If path is a snapshot dir (has daily_signals.csv + meta.json), return it; else pick the newest valid subdir
    if _is_snapshot_dir(path):
        return path
    # try deepest level: outputs/<asset>/<snapshot>, exclude non-snapshots (e.g., outputs/golden/*)
    candidates = [p for p in glob.glob(os.path.join(path, '*', '*')) if _is_snapshot_dir(p)]
    if not candidates:
        raise FileNotFoundError(f'No snapshot dir found under {path}')
    # choose latest by mtime
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def _load_daily(out_dir: str) -> pd.DataFrame:
    p = os.path.join(out_dir, 'daily_signals.csv')
    df = pd.read_csv(p, parse_dates=['date_utc'])
    df = df.set_index('date_utc')
    return df


def _load_daily_q(out_dir: str) -> pd.DataFrame:
    p = os.path.join(out_dir, 'daily_quantiles.csv')
    if not os.path.isfile(p):
        # In hour-native mode we may not write daily quantiles; return empty
        return pd.DataFrame()
    df = pd.read_csv(p, parse_dates=['date_utc']).set_index('date_utc')
    return df


def run_checks(out_root_or_snapshot: str) -> bool:
    """Return True if all checks pass; else False. Prints diagnostics.

    Checks performed:
    - Structural/invariant checks on latest snapshot (or given snapshot).
    - If a golden baseline exists under `<out_root>/golden/<asset>/daily_signals.csv`,
      compare daily_signals with the snapshot (exact match on common columns).
    """
    ok = True
    snap = _resolve_snapshot_dir(out_root_or_snapshot)
    day = _load_daily(snap)
    q = _load_daily_q(snap)

    def fail(msg: str):
        nonlocal ok
        ok = False
        print('[FAIL]', msg)

    # Required columns
    required_day_cols = {'blue_pre','redA','redB','red','blue','orange','pressure','yellow'}
    missing_cols = required_day_cols - set(day.columns)
    if missing_cols:
        fail(f'missing columns in daily_signals: {missing_cols}')

    # Invariants
    if not day.empty:
        # red must cover redA
        mask = (day['redA'] == True) & (day['red'] != True)
        if mask.any():
            fail(f'red does not cover redA at {list(day[mask].index[:5])}...')

        # blue and red disjoint
        mask = (day['blue'] == True) & (day['red'] == True)
        if mask.any():
            fail(f'blue intersects red at {list(day[mask].index[:5])}...')

        # redB implies red and blue_pre on that day
        mask = (day['redB'] == True) & (day['red'] != True)
        if mask.any():
            fail(f'redB without red at {list(day[mask].index[:5])}...')
        mask = (day['redB'] == True) & (day['blue_pre'] != True)
        if mask.any():
            fail(f'redB without blue_pre at {list(day[mask].index[:5])}...')

        # yellow consistency: in hour-native mode this file may be absent
        if not q.empty and {'Count7D','Q95_Count7D'} <= set(q.columns):
            cond = (q['Count7D'] > q['Q95_Count7D'])
            mismatch = (day['yellow'] == True) & (~cond.reindex(day.index).fillna(False))
            if mismatch.any():
                fail(f'yellow true where Count7D <= Q95_Count7D at {list(day[mismatch].index[:5])}...')

    if ok:
        print('[PASS] All invariants hold at snapshot:', snap)

    # Golden baseline comparison (optional)
    # Determine out_root and asset
    try:
        meta_path = os.path.join(snap, 'meta.json')
        asset = None
        if os.path.isfile(meta_path):
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
                asset = meta.get('asset')
        # out_root: if input was snapshot -> two parents up, else use as-is
        if os.path.isfile(os.path.join(out_root_or_snapshot, 'daily_signals.csv')):
            out_root = str(Path(out_root_or_snapshot).parents[1])
        else:
            out_root = out_root_or_snapshot
        if asset:
            golden_dir = os.path.join(out_root, 'golden', asset)
        else:
            # fallback to generic golden directory
            golden_dir = os.path.join(out_root, 'golden')
        golden_csv = os.path.join(golden_dir, 'daily_signals.csv')
        if os.path.isfile(golden_csv):
            golden = pd.read_csv(golden_csv, parse_dates=['date_utc']).set_index('date_utc')
            # Align on intersection of dates and columns
            idx = day.index.intersection(golden.index)
            cols = sorted(set(day.columns).intersection(golden.columns))
            d1 = day.reindex(idx)[cols]
            d2 = golden.reindex(idx)[cols]
            diffs = []
            for c in cols:
                if (d1[c].fillna(False) != d2[c].fillna(False)).any():
                    diffs.append(c)
            if diffs:
                ok = False
                print(f"[FAIL] Golden mismatch in columns: {diffs} (compare {golden_csv})")
            else:
                print('[PASS] Golden baseline matches for columns:', ','.join(cols))
        else:
            print('[INFO] Golden baseline not found; skip golden comparison:', golden_csv)
    except Exception as e:
        ok = False
        print('[FAIL] Golden comparison error:', repr(e))

    return ok
