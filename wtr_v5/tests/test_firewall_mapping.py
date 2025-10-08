from __future__ import annotations

import pandas as pd

from wtr_v5.signals import compute_daily_signals
from wtr_v5.firewall import finalize_daily, map_daily_to_hourly
from wtr_v5.params import ParamSet


def _build_sample_daily_and_q():
    idx = pd.date_range('2025-01-01', periods=10, freq='D')
    sum_vals = [120, 95, 96, 93, 60, 160, 120, 80, 130, 70]
    mean_vals = [67, 69, 69, 69, 80, 99.5, 74, 80, 67, 80]
    daily = pd.DataFrame({'Sum': sum_vals, 'Mean': mean_vals}, index=idx)

    q = pd.DataFrame(index=idx)
    q['Q95_Sum'] = 100.0
    q['Q92_5_Sum'] = 90.0
    q['Q99_Sum'] = 150.0
    # omit Q90_Sum to trigger fallback in orange
    q['Q70_Mean'] = 70.0
    q['Q68_Mean'] = 68.0
    q['Q75_Mean'] = 75.0
    q['Q98_5_Mean'] = 98.5
    return daily, q


def run():
    # Build partial signals
    daily, q = _build_sample_daily_and_q()
    partial = compute_daily_signals(daily, q, ParamSet())

    # Inject simple Count7D frame to produce yellow on two specific days
    idx = daily.index
    count7 = pd.DataFrame(index=idx)
    count7['Count7D'] = 0.0
    count7['Q95_Count7D'] = 0.0
    # Make yellow true on d5 and d8
    count7.iloc[4, count7.columns.get_loc('Count7D')] = 1.0
    count7.iloc[7, count7.columns.get_loc('Count7D')] = 2.0

    final = finalize_daily(partial, count7)
    # yellow should be true at d5 and d8 only
    expected_yellow = [False, False, False, False, True, False, False, True, False, False]
    assert list(final['yellow']) == expected_yellow, f"yellow pattern mismatch: {list(final['yellow'])}"

    # Map to hourly: verify values repeat across the day's 24 hours
    hidx = pd.date_range('2025-01-01 00:00', periods=10*24, freq='h')
    hourly = map_daily_to_hourly(final, hidx)

    # For 2025-01-02, blue should be True for all 24 hours (from deterministic sample)
    mask_d2 = hourly.index.normalize() == pd.Timestamp('2025-01-02')
    assert hourly.loc[mask_d2, 'blue'].all(), "blue should be true for all hours of 2025-01-02"

    # For 2025-01-04, red should be True for all 24 hours (redB day)
    mask_d4 = hourly.index.normalize() == pd.Timestamp('2025-01-04')
    assert hourly.loc[mask_d4, 'red'].all(), "red should be true for all hours of 2025-01-04"

    # For 2025-01-07, orange should be True for all 24 hours
    mask_d7 = hourly.index.normalize() == pd.Timestamp('2025-01-07')
    assert hourly.loc[mask_d7, 'orange'].all(), "orange should be true for all hours of 2025-01-07"

    print("OK: test_firewall_mapping")


if __name__ == '__main__':
    run()

