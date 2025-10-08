# WTR v5 Deployment Guide

This guide shows two quick ways to use the current version of the project:

- A. Serve existing outputs (no pipeline run)
- B. Re-run the pipeline locally, then serve via API

Assumptions
- Python 3.10+ is available (3.11 recommended)
- `pip` is available

Install dependencies
- Windows (PowerShell):
  - `cd WTR_Codebase/WTR_Codebase`
  - `py -3 -m pip install -r requirements.txt`
- Linux/macOS:
  - `cd WTR_Codebase/WTR_Codebase`
  - `python3 -m venv .venv && source .venv/bin/activate`
  - `python -m pip install -r requirements.txt`

Option A — Serve existing snapshot (no pipeline)
1) Place a prepared snapshot directory under your outputs root, e.g.:
   `outputs/BTC/<q_snapshot_id>/`
2) Set environment variable `OUTPUTS_ROOT` to the outputs root directory
   - Windows (PowerShell): `setx OUTPUTS_ROOT "D:\\WTR\\outputs"`
   - Linux/macOS (bash): `export OUTPUTS_ROOT=/opt/wtr/outputs`
3) Start the API server from `WTR_Codebase/WTR_Codebase`:
   - `python -m uvicorn api.app:app --host 0.0.0.0 --port 8000`
4) Test endpoints:
   - `GET /api/v1/health`
   - `GET /api/v1/snapshots?asset=BTC`
   - `GET /api/v1/views/signal-overlay?asset=BTC&snapshot=<q_snapshot_id>`

Option B — Re-run pipeline locally, then serve via API
1) Prepare input CSV (e.g., `BTC_transfers_volume_to_exchanges.csv`)
2) Run the pipeline (hour-native spec example):
   - Windows:  
     `python -m wtr_v5.cli run --data-path "D:\\path\\to\\BTC_transfers_volume_to_exchanges.csv" --out-dir "D:\\WTR\\outputs" --config "configs/btc_hour_native_spec.yaml"`
   - Linux/macOS:  
     `python -m wtr_v5.cli run --data-path "/data/BTC_transfers_volume_to_exchanges.csv" --out-dir "/opt/wtr/outputs" --config "configs/btc_hour_native_spec.yaml"`
3) Optional checks:
   - `python -m wtr_v5.cli check --out-dir "<outputs root>"`
4) Start the API with `OUTPUTS_ROOT` pointing to your outputs root:
   - `python -m uvicorn api.app:app --host 0.0.0.0 --port 8000`

Notes
- CLI uses `wtr_v5/orchestrator2.py`; API currently imports `wtr_v5/orchestrator.py`. If exact parity is required, switch the API to use `orchestrator2`.
- Do not commit `outputs/` or `data/` into Git; they are ignored via `.gitignore`.

