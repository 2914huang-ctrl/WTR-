from __future__ import annotations
import json
import os
import math
from typing import Dict, Any
import pandas as pd
import numpy as np


def _nan_stats(df: pd.DataFrame) -> Dict[str, Any]:
    n = len(df)
    stats = {}
    for c in df.columns:
        s = df[c]
        if s.dtype == bool:
            # Boolean column NaN check
            na = s.isna().sum()
            stats[c] = {
                'nan': int(na),
                'nan_pct': float(na / n) if n else 0.0,
                'true_count': int((s == True).sum()),
            }
        else:
            na = s.isna().sum()
            stats[c] = {
                'nan': int(na),
                'nan_pct': float(na / n) if n else 0.0,
                'min': None if s.dropna().empty else float(np.nanmin(s.values.astype(float))),
                'max': None if s.dropna().empty else float(np.nanmax(s.values.astype(float))),
            }
    return {'rows': int(n), 'columns': list(df.columns), 'stats': stats}


def build_dq_report(features_hour: pd.DataFrame, daily_quantiles: pd.DataFrame, daily_signals: pd.DataFrame) -> Dict[str, Any]:
    rep: Dict[str, Any] = {}
    rep['hourly_features'] = _nan_stats(features_hour)
    rep['daily_quantiles'] = _nan_stats(daily_quantiles)
    rep['daily_signals'] = _nan_stats(daily_signals)
    return rep


def write_json(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

