# WTR v5 Codebase

English folder name, Chinese content allowed inside code comments and docs.

目录概览（建议）：
- `wtr_v5/` 核心包
  - `data_io.py`：CSV 加载与 10m→1H 重采样
  - `quantiles.py`：日度滚动分位（含当日）、Count7D 分位
  - `signals.py`：蓝/红A/红B/橙/压力点/黄色 的判定
  - `firewall.py`：合并顺序与 1D→1H 映射
 - `orchestrator.py`：顺序与依赖编排（轻量）
  - `metadata.py`：`spec_hash/config_hash/q_snapshot_id` 生成与 `meta.json`
  - `dq.py`：数据质量报告（DQ）生成
  - `params.py`：参数集（阈值/窗口）与默认配置
  - `cli.py`：命令行入口 `python -m wtr_v5.cli run ...`
- `run_pipeline.py`：直接运行的简化脚本
- `requirements.txt`：依赖（pandas/numpy 等）

运行示例：
- `python -m wtr_v5.cli run --data-path "D:\\WTR\\data\\BTC_transfers_volume_to_exchanges.csv" --out-dir "D:\\WTR\\outputs" --asset BTC`
- 产物目录：`outputs/<asset>/<q_snapshot_id>/`，含 `meta.json`、`run_report.json`、`dq_report.json`

快速部署
- 参见 `DEPLOY.md` 获取两种使用方式：
  - 使用现成快照直接启动 API（无需重跑管线）
  - 本地重跑管线后启动 API

版本说明
- 自 v1.0.1 起，CLI 与 API 同步使用 `wtr_v5/orchestrator2.py`，运行逻辑一致。
