from __future__ import annotations
from collections import Counter, deque
import pandas as pd
from .params import ParamSet
from .shock_modes import variant_from_params, build_variant_frame

_WINDOW14 = pd.Timedelta(days=14)
_WINDOW30 = pd.Timedelta(days=30)


def _compute_redb_distinct(index, blue_pre: pd.Series, redA: pd.Series, freq) -> tuple[pd.Series, pd.Series]:
    idx = pd.Index(index)
    bp = blue_pre.reindex(idx).fillna(False).to_numpy(dtype=bool)
    ra = redA.reindex(idx).fillna(False).to_numpy(dtype=bool)

    redB = pd.Series(False, index=idx)
    blue_final = pd.Series(False, index=idx)

    hours14: deque[pd.Timestamp] = deque()
    hours30: deque[pd.Timestamp] = deque()
    days14: Counter[pd.Timestamp] = Counter()
    days30: Counter[pd.Timestamp] = Counter()

    for i, ts in enumerate(idx):
        # drop history strictly older than the window (left-closed window [ts-жд, ts))
        while hours14 and hours14[0] < ts - _WINDOW14:
            old = hours14.popleft()
            day = old.normalize()
            days14[day] -= 1
            if days14[day] <= 0:
                del days14[day]
        while hours30 and hours30[0] < ts - _WINDOW30:
            old = hours30.popleft()
            day = old.normalize()
            days30[day] -= 1
            if days30[day] <= 0:
                del days30[day]

        if ra[i] or not bp[i]:
            continue

        if len(days14) >= freq.count14 or len(days30) >= freq.count30:
            redB.iat[i] = True
        else:
            blue_final.iat[i] = True
            hours14.append(ts)
            hours30.append(ts)
            day = ts.normalize()
            days14[day] += 1
            days30[day] += 1

    return redB, blue_final


def compute_daily_signals(daily: pd.DataFrame, q: pd.DataFrame, params: ParamSet) -> pd.DataFrame:
    th = params.thresholds
    freq = params.freq
    shock_variant_daily = variant_from_params(params, mode='daily')
    shock_multiplier = float(shock_variant_daily.multiplier)

    redA = (daily['Sum'] > q['Q95_Sum']) & (daily['Mean'] <= q['Q68_Mean'])
    redA = redA.fillna(False)
    blue_pre = (daily['Sum'] > q['Q92_5_Sum']) & (daily['Mean'] <= q['Q70_Mean']) & (~redA)
    blue_pre = blue_pre.fillna(False)

    redB, blue_final = _compute_redb_distinct(daily.index, blue_pre, redA, freq)
    red = redA | redB
    blue = blue_pre & (~red)

    if 'Q90_Sum' in q.columns:
        q90 = q['Q90_Sum']
    else:
        q90 = q['Q95_Sum'] * 0.95
    orange = (daily['Sum'] > q90) & (daily['Mean'] <= q['Q75_Mean']) & (daily['Sum'] > (q90 * shock_multiplier))
    orange = orange.fillna(False)

    pressure = (daily['Sum'] > q['Q99_Sum']) & (daily['Mean'] > q['Q98_5_Mean'])
    pressure = pressure.fillna(False)

    out = pd.DataFrame(index=daily.index)
    out['blue_pre'] = blue_pre
    out['redA'] = redA
    out['redB'] = redB
    out['red'] = red
    out['blue'] = blue
    out['orange'] = orange
    out['pressure'] = pressure
    return out


def compute_hourly_signals(hourly: pd.DataFrame, qh: pd.DataFrame, params: ParamSet) -> pd.DataFrame:
    th = params.thresholds
    freq = params.freq

    sum_s = hourly['Sum_hour']
    mean_s = hourly['Mean_hour']

    redA = (sum_s > qh['Q95_Sum_h']) & (mean_s <= qh['Q68_Mean_h'])
    redA = redA.fillna(False)
    blue_base_h = (sum_s > qh['Q92_5_Sum_h']) & (mean_s <= qh['Q70_Mean_h'])
    blue_base_h = blue_base_h.fillna(False)
    blue_pre = blue_base_h & (~redA)
    blue_pre = blue_pre.fillna(False)

    redB, blue_final = _compute_redb_distinct(hourly.index, blue_pre, redA, freq)
    red = redA | redB
    blue = blue_pre & (~red)

    shock_variant = variant_from_params(params, mode='hourly')
    shock_frame = build_variant_frame(hourly[['Sum_hour', 'Mean_hour']], params, shock_variant)
    orange = shock_frame['shock_h'].fillna(False)

    pressure = (sum_s > qh['Q99_Sum_h']) & (mean_s > qh['Q98_5_Mean_h'])
    pressure = pressure.fillna(False)

    out = pd.DataFrame(index=hourly.index)
    out['blue_base_h'] = blue_base_h
    out['blue_pre'] = blue_pre
    out['redA'] = redA
    out['redB'] = redB
    out['red'] = red
    out['blue'] = blue
    out['orange'] = orange
    out['pressure'] = pressure
    return out


