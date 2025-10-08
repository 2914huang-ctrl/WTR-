from __future__ import annotations
import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Iterable
import pandas as pd
from .params import ParamSet
from .config import dump_params_to_yaml


DEFAULT_DOCS_DIR = r"D:\WTR\docs\WTR_V5_Spec"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_spec_hash(docs_dir: str | None = None) -> str:
    """对规范目录的六个主文件做内容哈希，合并成总 hash。找不到则返回 'unknown'。"""
    base = docs_dir or DEFAULT_DOCS_DIR
    if not os.path.isdir(base):
        return 'unknown'
    # Six files start with 'WTR_v5_' and Conversation
    names = [
        'WTR_v5_Implementation_and_Delivery.md',
        'WTR_v5_Parameters_and_Signal_Definitions.md',
        'WTR_v5_Architecture_and_Extensibility.md',
        'WTR_v5_Issues_and_Improvements.md',
        'WTR_v5_Getting_Started.md',
        'Conversation_and_Spec_Confirmations.md',
    ]
    blobs: list[bytes] = []
    for n in names:
        p = os.path.join(base, n)
        if not os.path.isfile(p):
            continue
        with open(p, 'rb') as f:
            content = f.read().replace(b'\r\n', b'\n')
            blobs.append(hashlib.sha256(content).digest())
    if not blobs:
        return 'unknown'
    merged = b''.join(blobs)
    return _sha256_bytes(merged)


def compute_config_hash(params: ParamSet) -> str:
    yaml_text = dump_params_to_yaml(params)
    data = yaml_text.encode('utf-8').replace(b'\r\n', b'\n')
    return _sha256_bytes(data)


def compute_q_snapshot_id(q_df: pd.DataFrame) -> str:
    """Compute snapshot id from a quantiles DataFrame (daily or hourly).

    Uses all columns starting with 'Q' and the full index range to build a
    short content hash. Works for both daily- and hourly-frequency frames.
    """
    if q_df is None or q_df.empty:
        return 'empty'
    cols = [c for c in q_df.columns if c.startswith('Q')]
    if not cols:
        return 'empty'
    df = q_df[cols].copy()
    payload = df.to_csv(index=True).encode('utf-8')
    h = _sha256_bytes(payload)[:10]
    start = df.index.min().strftime('%Y%m%d')
    end = df.index.max().strftime('%Y%m%d')
    return f"{start}_{end}_{h}"


def make_run_meta(asset: str, spec_hash: str, params: ParamSet, q_snapshot_id: str) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    run_id = _sha256_bytes(f"{asset}|{now}|{q_snapshot_id}".encode())[:12]
    return {
        'asset': asset,
        'spec_version': 'v5',
        'spec_hash': spec_hash,
        'param_version': params.param_version,
        'config_hash': compute_config_hash(params),
        'q_snapshot_id': q_snapshot_id,
        'run_id': run_id,
        'generated_at': now,
    }


def write_meta_json(path: str, meta: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, sort_keys=False)
