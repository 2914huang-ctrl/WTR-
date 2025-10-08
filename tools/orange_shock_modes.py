from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from wtr_v5.config import load_params_from_yaml
from wtr_v5.shock_modes import ShockVariant, evaluate_variants


DEFAULT_VARIANTS: List[ShockVariant] = [
    ShockVariant('D0', multiplier=1.20, sum_include_current=False, mean_include_current=False),
    ShockVariant('D1', multiplier=1.32, sum_include_current=True, mean_include_current=False),
    ShockVariant('D2', multiplier=1.32, sum_include_current=True, mean_include_current=True),
    ShockVariant('D3', multiplier=1.32, sum_include_current=True, mean_include_current=False, q_mean=0.68),
]


def _ensure_snapshot(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f'snapshot dir not found: {path}')
    required = ['hourly_features.csv']
    for name in required:
        if not (path / name).exists():
            raise FileNotFoundError(f'snapshot missing {name}: {path / name}')


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate Shock variants (D0-D3) and export comparison tables')
    parser.add_argument('--snapshot', required=True, help='Path to snapshot directory containing hourly_features.csv')
    parser.add_argument('--config', required=True, help='YAML config used for window/threshold defaults')
    args = parser.parse_args()

    snapshot = Path(args.snapshot).resolve()
    _ensure_snapshot(snapshot)
    cfg = load_params_from_yaml(args.config)

    hourly_path = snapshot / 'hourly_features.csv'
    hourly = pd.read_csv(hourly_path, parse_dates=['timestamp_utc']).set_index('timestamp_utc')

    results = evaluate_variants(hourly, cfg, DEFAULT_VARIANTS)

    threshold_track = results['threshold_track']
    if not threshold_track.empty:
        cols = ['timestamp_utc', 'mode', 'sum_h', 'mean_h', 'q_sum', 'q_sum_mult', 'q_mean', 'sum_gt_q', 'mean_le_q', 'sum_gt_q_mult', 'shock_h', 'multiplier']
        threshold_track = threshold_track[cols]
        threshold_track = threshold_track.sort_values(['timestamp_utc', 'mode']).reset_index(drop=True)
    threshold_track.to_csv(snapshot / 'threshold_track.csv', index=False)

    lead_table = results['lead_table']
    if not lead_table.empty:
        lead_cols = ['mode', 'cluster_id', 'cluster_start_utc', 'cluster_end_utc', 'hours_in_cluster', 'orange_ts_utc', 'peak_ts_utc', 'lead_hours', 'sum_at_orange', 'mean_at_orange', 'q_sum_at_orange', 'q_mean_at_orange', 'sum_at_peak', 'mean_at_peak', 'orange_day_utc']
        lead_table = lead_table[lead_cols]
    lead_table.to_csv(snapshot / 'orange_timing_lead.csv', index=False)

    gate_rates = results['gate_rates']
    gate_cols = ['mode', 'hours_total', 'shock_hours', 'shock_days', 'rate_sum_gt_q', 'rate_mean_le_q', 'rate_sum_gt_q_mult', 'rate_conjunction', 'lead_median', 'lead_mean', 'lead_p25', 'lead_p75']
    gate_rates = gate_rates[gate_cols]
    gate_rates = gate_rates.sort_values('mode').reset_index(drop=True)
    gate_rates.to_csv(snapshot / 'gate_rates.csv', index=False)

    print(f'Wrote {snapshot / "threshold_track.csv"}')
    print(f'Wrote {snapshot / "orange_timing_lead.csv"}')
    print(f'Wrote {snapshot / "gate_rates.csv"}')


if __name__ == '__main__':
    main()
