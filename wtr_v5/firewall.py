from __future__ import annotations
import pandas as pd


def finalize_daily(daily_partial: pd.DataFrame, count7d_df: pd.DataFrame) -> pd.DataFrame:
    # daily_partial has: blue_pre, redA, redB, red, blue, orange, pressure
    out = daily_partial.copy()
    yellow = (count7d_df['Count7D'] > count7d_df['Q95_Count7D']).fillna(False)
    out['yellow'] = yellow
    return out


def map_daily_to_hourly(daily_signals: pd.DataFrame, hourly_index: pd.DatetimeIndex) -> pd.DataFrame:
    # Reindex by day for each hour
    # daily_signals index should be normalized to midnight UTC
    day_index_for_hours = pd.to_datetime(hourly_index.normalize())
    hourly = daily_signals.reindex(day_index_for_hours).set_index(hourly_index)
    return hourly


def finalize_hourly(hourly_partial: pd.DataFrame, count7h_df: pd.DataFrame) -> pd.DataFrame:
    # hourly_partial has: blue_pre, redA, redB, red, blue, orange, pressure
    out = hourly_partial.copy()
    yellow = (count7h_df['Count7H'] > count7h_df['Q95_Count7H']).fillna(False)
    out['yellow'] = yellow
    return out
