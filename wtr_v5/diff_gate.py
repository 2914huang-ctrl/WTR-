from __future__ import annotations
import os
import pandas as pd
from typing import Iterable


def _load_csv(path: str, index_col: str | None = None, parse_dates: list[str] | None = None) -> pd.DataFrame:
    kwargs = {}
    if parse_dates:
        kwargs['parse_dates'] = parse_dates
    df = pd.read_csv(path, **kwargs)
    if index_col and index_col in df.columns:
        df = df.set_index(index_col)
    return df


def _read_daily(dir_path: str) -> pd.DataFrame:
    return _load_csv(os.path.join(dir_path, 'daily_signals.csv'), index_col='date_utc', parse_dates=['date_utc'])


def compare_dirs(baseline_dir: str, candidate_dir: str, allow_columns: Iterable[str] = ()) -> bool:
    """Non‑Interference Gate: candidate must not differ from baseline except in allowed columns.

    Returns True if gate passes, else False. Prints a small summary of differences.
    """
    base = _read_daily(baseline_dir)
    cand = _read_daily(candidate_dir)
    # Align on index
    idx = base.index.intersection(cand.index)
    base = base.reindex(idx)
    cand = cand.reindex(idx)

    # Columns in common
    cols = sorted(set(base.columns).intersection(cand.columns))
    allowed = set(allow_columns or ())
    ok = True
    for c in cols:
        if c in allowed:
            continue
        diff_mask = (base[c].fillna(False) != cand[c].fillna(False))
        if diff_mask.any():
            print(f"[DIFF] Column '{c}' differs at {list(idx[diff_mask][:5])} ...")
            ok = False
    if ok:
        print('[PASS] Non‑Interference Gate passed')
    return ok

