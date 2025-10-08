from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from wtr_v5.config import load_params_from_yaml
from wtr_v5.diagnose import _build_orange_compare


def build_orange_comparison(snapshot: Path, config: Path) -> Dict[str, Any]:
    params = load_params_from_yaml(str(config))

    feats = pd.read_csv(snapshot / "hourly_features.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    q_hour = pd.read_csv(snapshot / "hourly_quantiles.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    hs = pd.read_csv(snapshot / "hourly_signals.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    ds = pd.read_csv(snapshot / "daily_signals.csv", parse_dates=["date_utc"]).set_index("date_utc")

    dfs = {
        'features': feats,
        'quantiles': q_hour,
        'hour_signals': hs,
        'day_signals': ds,
    }
    info = _build_orange_compare(dfs, params, str(snapshot))

    year_matrix = info.get('year_matrix')
    if isinstance(year_matrix, pd.DataFrame):
        year_matrix_dict = year_matrix.astype(int).to_dict(orient='index')
    else:
        year_matrix_dict = year_matrix or {}

    shock_series = info.get('shock_h')
    shock_hits = int(shock_series.sum()) if isinstance(shock_series, pd.Series) else 0

    fc = info.get('formula_check', {})
    multiplier = fc.get('multiplier')
    if multiplier is None:
        multiplier = params.shock.multiplier if params.shock.multiplier is not None else params.thresholds.shock_multiplier

    summary = {
        'csv': info.get('csv'),
        'ranges': info.get('ranges', {}),
        'hour_rates': info.get('hour_rates', {}),
        'day_rates': info.get('day_rates', {}),
        'year_matrix': year_matrix_dict,
        'diff': info.get('diff', {}),
        'daily_alignment': info.get('daily_alignment', {}),
        'shock_hits': shock_hits,
        'threshold_multiplier': float(multiplier),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate orange signal comparison datasets")
    parser.add_argument("--snapshot", required=True, help="Snapshot directory (contains hourly_features.csv)")
    parser.add_argument("--config", required=True, help="YAML config that matches the snapshot")
    parser.add_argument("--summary-json", help="Optional path to dump JSON summary (defaults to snapshot/orange_summary.json)")
    args = parser.parse_args()

    snapshot = Path(args.snapshot).expanduser().resolve()
    config = Path(args.config).expanduser().resolve()
    summary = build_orange_comparison(snapshot, config)

    out_json = Path(args.summary_json) if args.summary_json else snapshot / "orange_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"orange_compare: {summary['csv']}")
    print(f"summary: {out_json}")


if __name__ == "__main__":
    main()
