from __future__ import annotations
import pandas as pd
import numpy as np
from .params import Windows


def _infer_periods_per_day(index: pd.DatetimeIndex) -> int:
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return 1
    diffs = (index[1:] - index[:-1]).to_series(index=index[1:])
    med = diffs.median()
    if pd.isna(med) or med <= pd.Timedelta(0):
        return 1
    # e.g. 1h -> 24; 30min -> 48; 5min -> 288
    per_day = int(round(pd.Timedelta(days=1) / med))
    return max(1, min(per_day, 24 * 12))


def safe_rolling_quantile(series: pd.Series, q: float, windows: Windows, interpolation: str = 'linear') -> pd.Series:
    """Rolling quantile with robust NaN/boundary handling.

    Semantics: windows.quantile_days and windows.min_periods are defined in days.
    For sub-daily series (e.g., hourly), convert days -> number of rows using
    the series' median step.
    """
    per_day = _infer_periods_per_day(getattr(series, 'index', None))
    win = int(windows.quantile_days * per_day)
    base_minp = int(max(1, windows.min_periods * per_day))
    # Allow missingness: use the smaller of configured min_periods and 80% of window
    minp = min(base_minp, max(1, int(win * 0.8)))
    out = series.rolling(win, min_periods=minp).quantile(q, interpolation=interpolation)
    out = pd.to_numeric(out, errors='coerce').astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def compute_daily_quantiles(daily_df: pd.DataFrame, windows: Windows, include_current: bool = True) -> pd.DataFrame:
    # daily_df columns: Sum, Mean
    q = pd.DataFrame(index=daily_df.index)
    q['Q90_Sum'] = safe_rolling_quantile(daily_df['Sum'], 0.90, windows)
    q['Q92_5_Sum'] = safe_rolling_quantile(daily_df['Sum'], 0.925, windows)
    q['Q95_Sum'] = safe_rolling_quantile(daily_df['Sum'], 0.95, windows)
    q['Q99_Sum'] = safe_rolling_quantile(daily_df['Sum'], 0.99, windows)
    mean_s = pd.to_numeric(daily_df['Mean'], errors='coerce')
    q['Q70_Mean'] = safe_rolling_quantile(mean_s, 0.70, windows)
    q['Q68_Mean'] = safe_rolling_quantile(mean_s, 0.68, windows)
    q['Q75_Mean'] = safe_rolling_quantile(mean_s, 0.75, windows)
    q['Q98_5_Mean'] = safe_rolling_quantile(mean_s, 0.985, windows)
    if not include_current:
        q = q.shift(1)
    return q


def compute_count7d_and_threshold(daily_df: pd.DataFrame, q_daily: pd.DataFrame, windows: Windows, q: float = 0.95) -> pd.DataFrame:
    # Event: Sum > Q95(Sum)
    event = (daily_df['Sum'] > q_daily['Q95_Sum']).astype(float)
    count7 = event.rolling(windows.risk_zone_count_window_days, min_periods=1).sum()
    q95_count7 = safe_rolling_quantile(count7, q, windows)
    out = pd.DataFrame(index=daily_df.index)
    out['Count7D'] = count7
    if abs(q - 0.95) < 1e-9:
        out['Q95_Count7D'] = q95_count7
    else:
        qname = f"Q{str(q).replace('.', '_')}_Count7D"
        out[qname] = q95_count7
    return out


def compute_hourly_quantiles(hourly_df: pd.DataFrame, windows: Windows, include_current: bool = True) -> pd.DataFrame:
    # hourly_df columns: Sum_hour, Mean_hour
    q = pd.DataFrame(index=hourly_df.index)
    q['Q90_Sum_h'] = safe_rolling_quantile(hourly_df['Sum_hour'], 0.90, windows)
    q['Q92_5_Sum_h'] = safe_rolling_quantile(hourly_df['Sum_hour'], 0.925, windows)
    q['Q95_Sum_h'] = safe_rolling_quantile(hourly_df['Sum_hour'], 0.95, windows)
    q['Q99_Sum_h'] = safe_rolling_quantile(hourly_df['Sum_hour'], 0.99, windows)
    mean_h = pd.to_numeric(hourly_df['Mean_hour'], errors='coerce')
    q['Q70_Mean_h'] = safe_rolling_quantile(mean_h, 0.70, windows)
    q['Q68_Mean_h'] = safe_rolling_quantile(mean_h, 0.68, windows)
    q['Q75_Mean_h'] = safe_rolling_quantile(mean_h, 0.75, windows)
    q['Q98_5_Mean_h'] = safe_rolling_quantile(mean_h, 0.985, windows)
    if not include_current:
        q = q.shift(1)
    return q


def compute_count7h_and_threshold(hourly_df: pd.DataFrame, q_hour: pd.DataFrame, windows: Windows) -> pd.DataFrame:
    # Event: Sum_hour > Q95_Sum_h (hour-level), rolling 7-day window over hours
    event = (hourly_df['Sum_hour'] > q_hour['Q95_Sum_h']).astype(float)
    win = windows.risk_zone_count_window_days * 24
    count7h = event.rolling(win, min_periods=1).sum()
    # Use the same "days->rows" conversion for Count7H quantiles
    q95_count7h = safe_rolling_quantile(count7h, 0.95, windows)
    out = pd.DataFrame(index=hourly_df.index)
    out['Count7H'] = count7h
    out['Q95_Count7H'] = q95_count7h
    return out


def compute_count7d_threshold_from_event(event_d: pd.Series, windows: Windows, q: float = 0.95) -> pd.DataFrame:
    """Daily Count7D and its rolling quantile threshold from a daily event series.

    - event_d: boolean/0-1 Series at daily frequency.
    - windows: uses windows.risk_zone_count_window_days and windows.quantile_days/min_periods (in days).
    - q: quantile for threshold (e.g., 0.85 or 0.95).
    """
    ev = pd.to_numeric(event_d.astype(float), errors='coerce').fillna(0.0)
    count7 = ev.rolling(windows.risk_zone_count_window_days, min_periods=1).sum()
    qthr = safe_rolling_quantile(count7, q, windows)
    # Exclude current period by shifting threshold by 1
    qthr = qthr.shift(1)
    out = pd.DataFrame(index=event_d.index)
    out['Count7D'] = count7
    qname = f"Q{str(q).replace('.', '_')}_Count7D"
    out[qname] = qthr
    return out

