from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any, Iterable

import numpy as np
import pandas as pd

from wtr_v5.config import load_params_from_yaml
from wtr_v5.quantiles import compute_daily_quantiles
from wtr_v5.shock_modes import variant_from_params, build_variant_frame


MULTIPLIER_CANDIDATES = (1.20, 1.22, 1.25, 1.30)


def _nanmean(series: pd.Series) -> float:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(np.nanmean(arr))


def _load_snapshot(path: Path) -> Dict[str, pd.DataFrame]:
    feats = pd.read_csv(path / "hourly_features.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    q_hour = pd.read_csv(path / "hourly_quantiles.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    hs = pd.read_csv(path / "hourly_signals.csv", parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    ds = pd.read_csv(path / "daily_signals.csv", parse_dates=["date_utc"]).set_index("date_utc")
    return {
        "features": feats,
        "hourly_quantiles": q_hour,
        "hourly_signals": hs,
        "daily_signals": ds,
    }


def _daily_native(sum_d: pd.Series, mean_d: pd.Series, q90_d: pd.Series, q75_d: pd.Series, multiplier: float) -> pd.Series:
    return (sum_d > q90_d) & (mean_d <= q75_d) & (sum_d > (q90_d * multiplier))


def summarize(snapshot: Path, cfg_path: Path, multipliers: Iterable[float], baseline_snapshot: Path | None = None) -> Dict[str, Any]:
    cfg = load_params_from_yaml(str(cfg_path))

    data = _load_snapshot(snapshot)
    feats = data["features"]
    ds = data["daily_signals"]

    base_variant = variant_from_params(cfg, mode='grid_base')
    base_frame = build_variant_frame(feats[["Sum_hour", "Mean_hour"]], cfg, base_variant)
    sum_h = base_frame['sum_h']
    mean_h = base_frame['mean_h']
    q_sum = base_frame['q_sum']
    q_mean = base_frame['q_mean']

    # Native daily
    sum_d = sum_h.resample("1D").sum()
    mean_d = mean_h.resample("1D").apply(_nanmean)
    daily_df = pd.DataFrame({"Sum": sum_d, "Mean": mean_d})
    daily_q = compute_daily_quantiles(daily_df, cfg.windows, include_current=cfg.quantiles_include_current)
    q90_d = pd.to_numeric(daily_q["Q90_Sum"], errors="coerce")
    q75_d = pd.to_numeric(daily_q["Q75_Mean"], errors="coerce")
    native = _daily_native(sum_d, mean_d, q90_d, q75_d, float(base_variant.multiplier))

    # Baseline daily orange for comparison (if provided)
    baseline_daily = None
    if baseline_snapshot is not None and (baseline_snapshot / "daily_signals.csv").exists():
        baseline_daily = pd.read_csv(baseline_snapshot / "daily_signals.csv", parse_dates=["date_utc"]).set_index("date_utc")["orange"].astype(bool)

    results: Dict[str, Any] = {
        "native": {
            "counts": native.groupby(native.index.year).sum().astype(int).to_dict(),
            "total": int(native.sum()),
            "series": native.astype(bool).reindex(sum_d.index).fillna(False).tolist(),
        },
        "candidates": {},
        "summary": {
            "native_days": int(native.sum()),
            "hours_total": int(len(sum_h)),
            "base_multiplier": float(base_variant.multiplier),
            "base_q_sum": float(base_variant.q_sum),
            "base_q_mean": float(base_variant.q_mean),
        },
    }

    compare_index = native.index
    if baseline_daily is not None:
        baseline_daily = baseline_daily.reindex(compare_index).fillna(False)
        results["baseline"] = {
            "counts": baseline_daily.groupby(baseline_daily.index.year).sum().astype(int).to_dict(),
            "total": int(baseline_daily.sum()),
        }

    multiplier_list = [float(m) for m in multipliers]
    multiplier_list.append(float(base_variant.multiplier))
    # Preserve original order while ensuring uniqueness
    seen: Dict[float, None] = {}
    ordered_multipliers = []
    for m in multiplier_list:
        if m not in seen:
            seen[m] = None
            ordered_multipliers.append(m)

    for mult in ordered_multipliers:
        shock_h = ((sum_h > q_sum) & (mean_h <= q_mean) & (sum_h > (q_sum * mult))).fillna(False)
        orange_daily = shock_h.resample("1D").max().astype(bool)
        orange_daily = orange_daily.reindex(compare_index).fillna(False)
        counts = orange_daily.groupby(orange_daily.index.year).sum().astype(int).to_dict()
        entry = {
            "multiplier": float(mult),
            "counts": counts,
            "total": int(orange_daily.sum()),
            "series": orange_daily.tolist(),
        }
        if baseline_daily is not None:
            diff = (orange_daily != baseline_daily).groupby(orange_daily.index.year).sum().astype(int)
            entry["diff_vs_baseline"] = diff.to_dict()
            entry["l1_vs_baseline"] = int(diff.sum())
        results["candidates"][str(mult)] = entry

    return results

def select_best_candidate(results: Dict[str, Any]) -> str | None:
    candidates = results.get("candidates", {})
    best_key = None
    best_score = None
    for key, entry in candidates.items():
        score = entry.get("l1_vs_baseline")
        if score is None:
            continue
        if best_score is None or score < best_score:
            best_key = key
            best_score = score
    return best_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Orange signal multiplier analysis")
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline", help="Baseline snapshot for comparison")
    parser.add_argument("--output", help="Path to write JSON summary (default snapshot/orange_grid.json)")
    args = parser.parse_args()

    snapshot = Path(args.snapshot).resolve()
    cfg = Path(args.config).resolve()
    baseline = Path(args.baseline).resolve() if args.baseline else None

    results = summarize(snapshot, cfg, MULTIPLIER_CANDIDATES, baseline)
    best = select_best_candidate(results)
    results["best_multiplier"] = best

    out_path = Path(args.output) if args.output else snapshot / "orange_grid.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"grid summary: {out_path}")
    if best:
        print(f"best multiplier vs baseline: {best}")


if __name__ == "__main__":
    main()
