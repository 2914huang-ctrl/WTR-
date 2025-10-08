from __future__ import annotations

import pandas as pd

from wtr_v5.signals import compute_daily_signals
from wtr_v5.params import ParamSet


def _build_sample_daily_and_q():
    # 10 deterministic days
    idx = pd.date_range('2025-01-01', periods=10, freq='D')
    # Craft Sum/Mean to hit specific branches
    sum_vals = [
        112,  # d1: > Q95 -> candidate redA if mean low
        95,   # d2: blue_pre
        96,   # d3: blue_pre
        93,   # d4: blue_pre
        94,   # d5: blue_pre -> should upgrade to redB after three prior blue_final days
        60,   # d6: none
        160,  # d7: > Q99 -> pressure (with high mean)
        120,  # d8: orange via Q95*0.95*1.2 fallback, not redA/blue_pre
        80,   # d9: none
        112,  # d10: redA (mean low)
    ]
    mean_vals = [
        67,   # d1: <= Q68 -> redA
        69,   # d2: <= Q70 -> blue_pre
        69,   # d3: <= Q70 -> blue_pre
        69,   # d4: <= Q70 -> blue_pre (remains blue)
        69,   # d5: <= Q70 -> blue_pre (eligible for redB by frequency)
        80,   # d6: high mean
        99.5, # d7: > Q98.5 -> pressure
        74,   # d8: <= Q75 -> orange (with Sum threshold via fallback)
        80,   # d9: none
        67,   # d10: redA again
    ]
    daily = pd.DataFrame({'Sum': sum_vals, 'Mean': mean_vals}, index=idx)

    # Quantiles (constant baselines across days for determinism)
    q = pd.DataFrame(index=idx)
    q['Q95_Sum'] = 100.0
    q['Q92_5_Sum'] = 90.0
    q['Q99_Sum'] = 150.0
    # Intentionally omit Q90_Sum to cover fallback path in signals.orange
    q['Q70_Mean'] = 70.0
    q['Q68_Mean'] = 68.0
    q['Q75_Mean'] = 75.0
    q['Q98_5_Mean'] = 98.5
    return daily, q


def run():
    daily, q = _build_sample_daily_and_q()
    params = ParamSet()  # default thresholds: shock_multiplier=1.2, freq: count14=3, count30=4
    out = compute_daily_signals(daily, q, params)

    # Expected booleans by day index (1-based comments for clarity)
    # redA True on d1 and d10
    assert out['redA'].sum() == 2, f"redA count mismatch: {out['redA'].sum()}"
    assert out['redA'].iloc[0] and out['redA'].iloc[9], "redA days expected at d1 and d10"

    # blue_pre True on d2¨Cd5; but blue excludes any red day (only d5 becomes redB)
    assert out['blue_pre'].sum() == 4, f"blue_pre count mismatch: {out['blue_pre'].sum()}"

    # redB should occur on d5 after three prior blue_final days (d2¨Cd4)
    assert out['redB'].sum() == 1 and out['redB'].iloc[4], "redB expected at d5"

    # red covers redA and redB: expect d1, d5, d10
    expected_red = [True, False, False, False, True, False, False, False, False, True]
    assert list(out['red']) == expected_red, f"red pattern mismatch: {list(out['red'])}"

    # blue is blue_pre AND NOT red -> should be True on d2, d3, d4 only
    expected_blue = [False, True, True, True, False, False, False, False, False, False]
    assert list(out['blue']) == expected_blue, f"blue pattern mismatch: {list(out['blue'])}"

    # pressure on d7 (Sum>Q99 and Mean>Q98.5)
    assert out['pressure'].sum() == 1 and out['pressure'].iloc[6], "pressure expected at d7"

    # orange via fallback (Q90_Sum derived as 0.95*Q95_Sum=95; need Sum>95*1.2=114 and Mean<=Q75)
    assert out['orange'].sum() == 1 and out['orange'].iloc[7], "orange expected at d8 (fallback path)"

    print("OK: test_signals_deterministic")


if __name__ == '__main__':
    run()
