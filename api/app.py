from __future__ import annotations
import os
import json
from pathlib import Path
from typing import Optional, List

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from fastapi.responses import FileResponse

# Allow importing project modules by adding project root to sys.path
import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from views.overlay_render import render_overlay  # type: ignore
from wtr_v5.params import ParamSet
from wtr_v5.config import load_params_from_yaml
from wtr_v5.orchestrator2 import run_pipeline as run_wtr_pipeline
from wtr_v5.conformance import run_checks as run_conformance_checks


app = FastAPI(title="WTR v5 Read-Only API", version="0.2.0")


def outputs_root() -> Path:
    base = os.environ.get('OUTPUTS_ROOT', r"D:\\WTR\\outputs")
    p = Path(base)
    if not p.exists():
        raise FileNotFoundError(f"Outputs root not found: {p}")
    return p


def resolve_snapshot(asset: str, snapshot: Optional[str]) -> Path:
    root = outputs_root()
    asset_dir = root / asset
    if not asset_dir.exists():
        raise FileNotFoundError(f"Asset dir not found: {asset_dir}")
    if snapshot and snapshot != 'latest':
        snap_dir = asset_dir / snapshot
        if not snap_dir.exists():
            raise FileNotFoundError(f"Snapshot dir not found: {snap_dir}")
        return snap_dir
    # pick latest snapshot by mtime (exclude 'golden')
    candidates = [p for p in asset_dir.iterdir() if p.is_dir() and p.name != 'golden']
    if not candidates:
        raise FileNotFoundError(f"No snapshots under {asset_dir}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def list_assets() -> List[str]:
    root = outputs_root()
    return sorted([p.name for p in root.iterdir() if p.is_dir()])


def list_snapshots(asset: str) -> List[str]:
    asset_dir = outputs_root() / asset
    if not asset_dir.exists():
        raise FileNotFoundError(f"Asset dir not found: {asset_dir}")
    snaps = [p.name for p in asset_dir.iterdir() if p.is_dir() and p.name != 'golden']
    snaps.sort()
    return snaps


def _slice_by_date(df: pd.DataFrame, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    if start:
        df = df[df.index >= pd.to_datetime(start)]
    if end:
        df = df[df.index <= pd.to_datetime(end)]
    return df


@app.get("/api/v1/health")
def health():
    try:
        root = str(outputs_root())
        assets = list_assets()
        return {"status": "ok", "outputs_root": root, "assets": assets, "version": app.version}
    except Exception as e:
        # still return JSON shape for observability
        return {"status": "degraded", "error": str(e), "version": app.version}


@app.get("/api/v1/assets")
def get_assets():
    try:
        return {"assets": list_assets()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/snapshots")
def get_snapshots(asset: str = Query("BTC")):
    try:
        snaps = list_snapshots(asset)
        latest = resolve_snapshot(asset, 'latest').name if snaps else None
        return {"asset": asset, "latest": latest, "snapshots": snaps}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/meta")
def get_meta(asset: str = Query("BTC"), snapshot: Optional[str] = Query(None)):
    try:
        snap_dir = resolve_snapshot(asset, snapshot)
        mp = snap_dir / 'meta.json'
        if not mp.exists():
            raise FileNotFoundError(f"meta.json not found in {snap_dir}")
        with mp.open('r', encoding='utf-8') as f:
            meta = json.load(f)
        return {"asset": asset, "snapshot": snap_dir.name, "meta": meta}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/views/signal-overlay", response_class=FileResponse)
def get_signal_overlay(
    asset: str = Query("BTC"),
    snapshot: Optional[str] = Query(None, description="Snapshot id or 'latest'"),
    frm: Optional[str] = Query(None, alias="from"),
    to: Optional[str] = None,
    width: int = 1600,
    height: int = 600,
    dpi: int = 110,
    log: bool = False,
    show_blue_pre: bool = False,
    mark_redB: bool = False,
):
    try:
        snap_dir = resolve_snapshot(asset, snapshot)
        out_path = snap_dir / "overlay_api.png"
        png = render_overlay(
            str(snap_dir),
            str(out_path),
            frm,
            to,
            width,
            height,
            dpi,
            log_price=log,
            show_blue_pre=show_blue_pre,
            mark_redB=mark_redB,
        )
        return FileResponse(png, media_type="image/png")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class RunPipelineRequest(BaseModel):
    data_path: Optional[str] = None
    out_dir: Optional[str] = None
    asset: str = "BTC"
    param_version: str = "1.0.0"
    docs_dir: Optional[str] = None
    config: Optional[str] = None
    signal_mode: Optional[str] = None
    quantiles_include_current: Optional[bool] = None
    daily_mean_mode: Optional[str] = None


@app.post("/api/v1/pipeline/run")
def api_run_pipeline(req: RunPipelineRequest):
    try:
        data_path = req.data_path or os.environ.get('WTR_DATA', r"D:\\WTR\\data\\BTC_transfers_volume_to_exchanges.csv")
        out_dir = req.out_dir or os.environ.get('OUTPUTS_ROOT', r"D:\\WTR\\outputs")
        params = ParamSet(asset=req.asset, param_version=req.param_version)
        if req.config:
            params = load_params_from_yaml(req.config)
        # Overrides
        if req.signal_mode is not None:
            params = ParamSet(
                asset=params.asset,
                param_version=params.param_version,
                windows=params.windows,
                thresholds=params.thresholds,
                freq=params.freq,
                signal_mode=req.signal_mode,
                quantiles_include_current=params.quantiles_include_current if req.quantiles_include_current is None else bool(req.quantiles_include_current),
                daily_mean_mode=req.daily_mean_mode or params.daily_mean_mode,
            )
        paths = run_wtr_pipeline(data_path, out_dir, params, docs_dir=req.docs_dir)
        return {"status": "ok", "paths": paths}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/v1/pipeline/check")
def api_check_pipeline(out_dir: Optional[str] = Query(None)):
    try:
        root = out_dir or os.environ.get('OUTPUTS_ROOT', r"D:\\WTR\\outputs")
        ok = run_conformance_checks(root)
        return {"status": "ok" if ok else "fail", "out_dir": root}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/signals/daily")
def get_signals_daily(
    asset: str = Query("BTC"),
    snapshot: Optional[str] = Query(None),
    start: Optional[str] = Query(None),
    end: Optional[str] = Query(None),
    columns: Optional[str] = Query(None, description="Comma-separated columns to include"),
    limit: int = Query(0, ge=0, description="Optional max rows (0=no limit)"),
):
    try:
        snap_dir = resolve_snapshot(asset, snapshot)
        p = snap_dir / 'daily_signals.csv'
        if not p.exists():
            raise FileNotFoundError(f"daily_signals.csv not found in {snap_dir}")
        df = pd.read_csv(p, parse_dates=['date_utc']).set_index('date_utc')
        df = _slice_by_date(df, start, end)
        if columns:
            cols = [c.strip() for c in columns.split(',') if c.strip()]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise HTTPException(status_code=400, detail=f"Unknown columns: {missing}")
            df = df[cols]
        if limit and limit > 0:
            df = df.iloc[:limit]
        payload = [{"date_utc": str(ts), **{c: (bool(v) if df[c].dtype==bool else (None if pd.isna(v) else v)) for c, v in row.items()}} for ts, row in df.to_dict(orient='index').items()]
        return {"asset": asset, "snapshot": snap_dir.name, "rows": payload}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/signals/hourly")
def get_signals_hourly(
    asset: str = Query("BTC"),
    snapshot: Optional[str] = Query(None),
    start: Optional[str] = Query(None),
    end: Optional[str] = Query(None),
    columns: Optional[str] = Query(None),
    limit: int = Query(0, ge=0),
):
    try:
        snap_dir = resolve_snapshot(asset, snapshot)
        p = snap_dir / 'hourly_signals.csv'
        if not p.exists():
            raise FileNotFoundError(f"hourly_signals.csv not found in {snap_dir}")
        df = pd.read_csv(p, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
        df = _slice_by_date(df, start, end)
        if columns:
            cols = [c.strip() for c in columns.split(',') if c.strip()]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise HTTPException(status_code=400, detail=f"Unknown columns: {missing}")
            df = df[cols]
        if limit and limit > 0:
            df = df.iloc[:limit]
        payload = [{"timestamp_utc": str(ts), **{c: (bool(v) if df[c].dtype==bool else (None if pd.isna(v) else v)) for c, v in row.items()}} for ts, row in df.to_dict(orient='index').items()]
        return {"asset": asset, "snapshot": snap_dir.name, "rows": payload}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/quantiles/daily")
def get_quantiles_daily(
    asset: str = Query("BTC"),
    snapshot: Optional[str] = Query(None),
    start: Optional[str] = Query(None),
    end: Optional[str] = Query(None),
    columns: Optional[str] = Query(None),
    limit: int = Query(0, ge=0),
):
    try:
        snap_dir = resolve_snapshot(asset, snapshot)
        p = snap_dir / 'daily_quantiles.csv'
        if not p.exists():
            raise FileNotFoundError(f"daily_quantiles.csv not found in {snap_dir}")
        df = pd.read_csv(p, parse_dates=['date_utc']).set_index('date_utc')
        df = _slice_by_date(df, start, end)
        if columns:
            cols = [c.strip() for c in columns.split(',') if c.strip()]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise HTTPException(status_code=400, detail=f"Unknown columns: {missing}")
            df = df[cols]
        if limit and limit > 0:
            df = df.iloc[:limit]
        payload = [{"date_utc": str(ts), **{c: (None if pd.isna(v) else v) for c, v in row.items()}} for ts, row in df.to_dict(orient='index').items()]
        return {"asset": asset, "snapshot": snap_dir.name, "rows": payload}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/quantiles/hourly")
def get_quantiles_hourly(
    asset: str = Query("BTC"),
    snapshot: Optional[str] = Query(None),
    start: Optional[str] = Query(None),
    end: Optional[str] = Query(None),
    columns: Optional[str] = Query(None),
    limit: int = Query(0, ge=0),
):
    try:
        snap_dir = resolve_snapshot(asset, snapshot)
        p = snap_dir / 'hourly_quantiles.csv'
        if not p.exists():
            raise FileNotFoundError(f"hourly_quantiles.csv not found in {snap_dir}")
        df = pd.read_csv(p, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
        df = _slice_by_date(df, start, end)
        if columns:
            cols = [c.strip() for c in columns.split(',') if c.strip()]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise HTTPException(status_code=400, detail=f"Unknown columns: {missing}")
            df = df[cols]
        if limit and limit > 0:
            df = df.iloc[:limit]
        payload = [{"timestamp_utc": str(ts), **{c: (None if pd.isna(v) else v) for c, v in row.items()}} for ts, row in df.to_dict(orient='index').items()]
        return {"asset": asset, "snapshot": snap_dir.name, "rows": payload}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/features/hourly")
def get_features_hourly(
    asset: str = Query("BTC"),
    snapshot: Optional[str] = Query(None),
    start: Optional[str] = Query(None),
    end: Optional[str] = Query(None),
    columns: Optional[str] = Query(None),
    limit: int = Query(0, ge=0),
):
    try:
        snap_dir = resolve_snapshot(asset, snapshot)
        p = snap_dir / 'hourly_features.csv'
        if not p.exists():
            raise FileNotFoundError(f"hourly_features.csv not found in {snap_dir}")
        df = pd.read_csv(p, parse_dates=['timestamp_utc']).set_index('timestamp_utc')
        df = _slice_by_date(df, start, end)
        if columns:
            cols = [c.strip() for c in columns.split(',') if c.strip()]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise HTTPException(status_code=400, detail=f"Unknown columns: {missing}")
            df = df[cols]
        if limit and limit > 0:
            df = df.iloc[:limit]
        payload = [{"timestamp_utc": str(ts), **{c: (None if pd.isna(v) else v) for c, v in row.items()}} for ts, row in df.to_dict(orient='index').items()]
        return {"asset": asset, "snapshot": snap_dir.name, "rows": payload}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
