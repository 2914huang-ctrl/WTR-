from __future__ import annotations
import os
import time
import pandas as pd
from .params import ParamSet
from . import data_io, quantiles, signals, firewall
from .metadata import compute_spec_hash, compute_q_snapshot_id, make_run_meta, write_meta_json
from .dq import build_dq_report, write_json as write_json_file
from .validation import build_hourly_validation


def _ensure_snapshot_dir(out_root: str, asset: str, q_snapshot_id: str) -> str:
    snap_dir = os.path.join(out_root, asset, q_snapshot_id)
    os.makedirs(snap_dir, exist_ok=True)
    return snap_dir


def run_pipeline(data_path: str, out_dir: str, params: ParamSet = ParamSet(), docs_dir: str | None = None) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)

    timings: dict[str, float] = {}
    t0 = time.time()
    # L0 -> L1 (10m -> 1H)
    df_raw = data_io.load_raw_csv(data_path)
    t1 = time.time(); timings['load_raw_csv_s'] = t1 - t0
    feats_h = data_io.resample_to_hour(df_raw, hourly_mean_mode=params.hourly_mean_mode)
    t2 = time.time(); timings['resample_to_hour_s'] = t2 - t1

    # Daily aggregates kept only for reporting/index alignment
    daily = data_io.aggregate_daily(feats_h, mean_mode=params.daily_mean_mode)
    t3 = time.time(); timings['aggregate_daily_s'] = t3 - t2

    q_daily: pd.DataFrame | None = None
    q_hour: pd.DataFrame | None = None

    if params.signal_mode == 'hour_native':
        # Hourly quantiles with day-based windows scaled to hours
        q_hour = quantiles.compute_hourly_quantiles(feats_h, params.windows, include_current=params.quantiles_include_current)
        t4 = time.time(); timings['hourly_quantiles_s'] = t4 - t3
        q_snapshot_id = compute_q_snapshot_id(q_hour)
    else:
        q_daily = quantiles.compute_daily_quantiles(daily, params.windows, include_current=params.quantiles_include_current)
        t4 = time.time(); timings['daily_quantiles_s'] = t4 - t3
        q_snapshot_id = compute_q_snapshot_id(q_daily)

    # Meta & snapshot directory
    spec_hash = compute_spec_hash(docs_dir)
    meta = make_run_meta(params.asset, spec_hash, params, q_snapshot_id)
    snap_dir = _ensure_snapshot_dir(out_dir, params.asset, q_snapshot_id)

    if params.signal_mode == 'hour_native':
        # Hour-native signals with hourly yellow (Count7H vs Q95_Count7H)
        sig_hour_partial = signals.compute_hourly_signals(feats_h, q_hour, params)
        t5 = time.time(); timings['signals_hour_partial_s'] = t5 - t4
        count7h = quantiles.compute_count7h_and_threshold(feats_h, q_hour, params.windows)
        sig_hourly = firewall.finalize_hourly(sig_hour_partial, count7h)
        t6 = time.time(); timings['signals_hour_finalize_s'] = t6 - t5

        # Optional warm-up gate: zero out signals before min_periods (days) from start
        try:
            warmup = int(getattr(params.windows, 'min_periods', 60))
        except Exception:
            warmup = 60
        gate_ts = feats_h.index.min() + pd.Timedelta(days=warmup)
        early = sig_hourly.index < gate_ts
        if early.any():
            bool_cols = [c for c in sig_hourly.columns if sig_hourly[c].dtype == bool]
            for c in bool_cols:
                sig_hourly.loc[early, c] = False

        # Derive daily view by aggregating hourly (any-of-hours), with exclusivity between red and blue
        grouped = sig_hourly.resample('1D')
        any_redA = grouped['redA'].max()
        any_redB = grouped['redB'].max()
        any_red = (any_redA | any_redB)
        any_blue = grouped['blue'].max() & (~any_red)
        any_blue_pre = grouped['blue_pre'].max() | any_redB
        any_orange = grouped['orange'].max()
        any_pressure = grouped['pressure'].max()
        # Daily yellow via daily events and Count7D vs Q85 (exclude current)
        event_h = (feats_h['Sum_hour'] > q_hour['Q95_Sum_h']).fillna(False)
        event_d = event_h.resample('1D').max().reindex(daily.index).fillna(False)
        c7d = quantiles.compute_count7d_threshold_from_event(event_d.astype(float), params.windows, q=0.85)
        tcols = [c for c in c7d.columns if c.endswith('Count7D') and c != 'Count7D']
        thr = c7d[tcols[0]] if tcols else pd.Series(index=c7d.index, dtype=float)
        yellow_d = (c7d['Count7D'] > thr).fillna(False)

        sig_daily = pd.DataFrame(index=daily.index)
        sig_daily['blue_pre'] = any_blue_pre.reindex(daily.index).fillna(False)
        sig_daily['redA'] = any_redA.reindex(daily.index).fillna(False)
        sig_daily['redB'] = any_redB.reindex(daily.index).fillna(False)
        sig_daily['red'] = any_red.reindex(daily.index).fillna(False)
        sig_daily['blue'] = any_blue.reindex(daily.index).fillna(False)
        sig_daily['orange'] = any_orange.reindex(daily.index).fillna(False)
        sig_daily['pressure'] = any_pressure.reindex(daily.index).fillna(False)
        sig_daily['yellow'] = yellow_d.reindex(daily.index).fillna(False)

        # Export trimming: drop warm-up history from final deliverables (hour-native only)
        warmup_days = int(getattr(params.windows, 'min_periods', 200))
        export_start_ts = feats_h.index.min() + pd.Timedelta(days=warmup_days)
        feats_h = feats_h[feats_h.index >= export_start_ts]
        q_hour = q_hour[q_hour.index >= export_start_ts]
        count7h = count7h[count7h.index >= export_start_ts]
        sig_hourly = sig_hourly[sig_hourly.index >= export_start_ts]
        # Hard assertions
        if not feats_h.empty and feats_h.index.min() < export_start_ts:
            raise AssertionError('export trimming failed for hourly_features')
        if not sig_hourly.empty and sig_hourly.index.min() < export_start_ts:
            raise AssertionError('export trimming failed for hourly_signals')
        if not q_hour.empty and q_hour.index.min() < export_start_ts:
            raise AssertionError('export trimming failed for hourly_quantiles')
        # Daily view aligned到该日零�?        sig_daily = sig_daily[sig_daily.index >= export_start_ts.normalize()]
    else:
        # Legacy daily-map mode
        sig_partial = signals.compute_daily_signals(daily, q_daily, params)
        t5 = time.time(); timings['signals_partial_s'] = t5 - t4
        count7 = quantiles.compute_count7d_and_threshold(daily, q_daily, params.windows)
        sig_daily = firewall.finalize_daily(sig_partial, count7)
        t6 = time.time(); timings['finalize_daily_s'] = t6 - t5
        sig_hourly = firewall.map_daily_to_hourly(sig_daily, feats_h.index)
        t7 = time.time(); timings['map_to_hourly_s'] = t7 - t6

    # Write outputs
    feats_h_path = os.path.join(snap_dir, 'hourly_features.csv')
    feats_h.to_csv(feats_h_path, index_label='timestamp_utc')

    daily_q_path = None
    hour_q_path = None
    if q_daily is not None:
        daily_q_path = os.path.join(snap_dir, 'daily_quantiles.csv')
        count7 = quantiles.compute_count7d_and_threshold(daily, q_daily, params.windows)
        (q_daily.join(count7)).to_csv(daily_q_path, index_label='date_utc')
    if q_hour is not None:
        hour_q_path = os.path.join(snap_dir, 'hourly_quantiles.csv')
        # Include Count7H with its threshold for transparency
        if params.signal_mode == 'hour_native':
            (q_hour.join(count7h)).to_csv(hour_q_path, index_label='timestamp_utc')
        else:
            q_hour.to_csv(hour_q_path, index_label='timestamp_utc')

    sig_day_path = os.path.join(snap_dir, 'daily_signals.csv')
    sig_daily.to_csv(sig_day_path, index_label='date_utc')

    sig_hour_path = os.path.join(snap_dir, 'hourly_signals.csv')
    sig_hourly.to_csv(sig_hour_path, index_label='timestamp_utc')

    meta_path = os.path.join(snap_dir, 'meta.json')
    write_meta_json(meta_path, meta)

    # DQ & RunReport
    dq_path = os.path.join(snap_dir, 'dq_report.json')
    dq_source_q = (q_daily.join(count7) if (q_daily is not None) else pd.DataFrame(index=daily.index))
    dq_obj = build_dq_report(feats_h, dq_source_q, sig_daily)
    write_json_file(dq_path, dq_obj)

    # Validation (hour-native)
    val_path = None
    if params.signal_mode == 'hour_native' and q_hour is not None:
        val_path = os.path.join(snap_dir, 'validation_report.json')
        val_obj = build_hourly_validation(feats_h, q_hour, sig_hourly)
        write_json_file(val_path, val_obj)

    run_report = {
        'timings_seconds': {k: round(v, 6) for k, v in timings.items()},
        'rows': {
            'hourly_features': int(len(feats_h)),
            'daily': int(len(daily)),
        },
        'counts_true_daily': {c: int(sig_daily[c].sum()) for c in sig_daily.columns if sig_daily[c].dtype == bool},
        'meta_ref': os.path.basename(meta_path),
    }
    if params.signal_mode == 'hour_native':
        run_report['export'] = {
            'warmup_days': int(getattr(params.windows, 'min_periods', 200)),
            'features_first_ts': (str(feats_h.index.min()) if not feats_h.empty else None),
            'signals_first_ts': (str(sig_hourly.index.min()) if not sig_hourly.empty else None),
        }

    runreport_path = os.path.join(snap_dir, 'run_report.json')
    write_json_file(runreport_path, run_report)

    return {
        'snapshot_dir': snap_dir,
        'features_hourly': feats_h_path,
        'quantiles_daily': daily_q_path,
        'quantiles_hourly': hour_q_path,
        'signals_daily': sig_day_path,
        'signals_hourly': sig_hour_path,
        'meta': meta_path,
        'dq_report': dq_path,
        'validation_report': val_path,
        'run_report': runreport_path,
    }
