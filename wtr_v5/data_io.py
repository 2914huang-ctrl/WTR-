from __future__ import annotations
import pandas as pd
import numpy as np


def load_raw_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalize column names we expect
    rename_map = {
        'transfers_volume_to_exchanges_mean': 'Mean',
        'transfers_volume_to_exchanges_sum': 'Sum',
        'price': 'Price',
    }
    df = df.rename(columns=rename_map)
    if 'time' not in df.columns:
        raise ValueError("CSV must contain 'time' column")
    # Basic ordering and datetime index in UTC
    ts = pd.to_datetime(df['time'], utc=True)
    df = df.assign(time=ts).sort_values('time').set_index('time')
    # Compute 10m TransferCount
    if 'Mean' not in df.columns or 'Sum' not in df.columns:
        raise ValueError("CSV must contain Mean and Sum columns (after rename)")
    mean = pd.to_numeric(df['Mean'], errors='coerce')
    sumv = pd.to_numeric(df['Sum'], errors='coerce')
    transfer_count_10m = np.where((mean > 0) & np.isfinite(mean), sumv / mean, 0.0)
    df['TransferCount_10m'] = transfer_count_10m
    # Price numeric
    if 'Price' in df.columns:
        df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
    return df


def resample_to_hour(df_10m: pd.DataFrame, hourly_mean_mode: str = 'weighted') -> pd.DataFrame:
    # Resample using left-closed, label left, to align with hour start
    rule = '1h'
    price_ohlc = df_10m['Price'].resample(rule, label='left', closed='left').ohlc() if 'Price' in df_10m else None
    sum_h = df_10m['Sum'].resample(rule, label='left', closed='left').sum()
    tc_h = df_10m['TransferCount_10m'].resample(rule, label='left', closed='left').sum()
    if hourly_mean_mode == 'unweighted':
        # 简单均值：以10m Mean的平均作为小时Mean
        mean_h = df_10m['Mean'].resample(rule, label='left', closed='left').mean()
    else:
        # 加权均值：Sum_hour / TransferCount_hour（保持现有默认语义）
        with np.errstate(divide='ignore', invalid='ignore'):
            mean_h = sum_h / tc_h
    mean_h = mean_h.where(tc_h > 0)

    out = pd.DataFrame(index=sum_h.index)
    if price_ohlc is not None:
        out['Price_Open'] = price_ohlc['open']
        out['Price_High'] = price_ohlc['high']
        out['Price_Low'] = price_ohlc['low']
        out['Price_Close'] = price_ohlc['close']
    out['Sum_hour'] = sum_h
    out['TransferCount_hour'] = tc_h
    out['Mean_hour'] = mean_h
    return out


def aggregate_daily(features_hour: pd.DataFrame, mean_mode: str = 'unweighted') -> pd.DataFrame:
    # Daily aggregation: Sum_day = sum(Sum_hour)
    # Mean_day:
    #   - 'unweighted': nanmean of hourly Mean
    #   - 'weighted'  : Sum_day / TransferCount_day (where count>0)
    day = pd.DataFrame(index=features_hour.index)
    day['Sum_hour'] = features_hour['Sum_hour']
    day['Mean_hour'] = features_hour['Mean_hour']
    day['TransferCount_hour'] = features_hour.get('TransferCount_hour')
    # Build daily frame
    sum_day = day['Sum_hour'].resample('1D').sum()
    # nanmean per day for Mean
    def _nanmean(s: pd.Series) -> float:
        vals = s.values.astype(float)
        m = np.nanmean(vals) if vals.size else np.nan
        return float(m) if np.isfinite(m) else np.nan
    if mean_mode == 'weighted' and 'TransferCount_hour' in day.columns:
        tc_day = day['TransferCount_hour'].resample('1D').sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            mean_day_w = sum_day / tc_day
        mean_day = mean_day_w.where(tc_day > 0)
    else:
        mean_day = day['Mean_hour'].resample('1D').apply(_nanmean)

    out = pd.DataFrame({'Sum': sum_day, 'Mean': mean_day})
    return out
