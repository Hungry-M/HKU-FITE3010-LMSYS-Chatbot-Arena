# Fusion 工作区证据索引

路径从 FITE3010 工作区根目录解析。逐题概率、训练数据和作业回执由工作区归档保管。可运行的 Kaggle Notebook 版本见两份交付页。

## ML PE

| 证据 | 工作区相对路径 |
| --- | --- |
| 新版成绩回执 | `deliverables/kaggle-ml-pe-latest/scores.json` |
| 串行成绩回执 | `deliverables/kaggle-ml-pe-joint/scores.json` |
| 并行成绩回执 | `deliverables/kaggle-ml-pe-parallel/scores.json` |
| 纯 ML 成绩 | `deliverables/kaggle-cross-data-blend/sparse-words-scores.json` |
| 纯 PE 成绩 | `deliverables/kaggle-pe-gemma12-direct/scores.json` |
| 新版协议 | `deliverables/kaggle-ml-pe-latest/production-protocol.json` |
| 原版协议 | `deliverables/kaggle-ml-pe-joint/production-protocol.json` |
| 联合运行入口 | `deliverables/kaggle-ml-pe-joint/run_joint.py` |
| 纯 ML 复核包 | `deliverables/ml-58964621-review/README.md` |
| Fusion 换版回放 | `tmp/fusion-snapshot-20261125/ml-pe-new-ml-replay-report.json` |
| 纯 PE 交付 | `deliverables/kaggle-pe-gemma12-direct/README.md` |
| PE 单独换版回放 | `tmp/fusion-snapshot-20261125/ml-pe-tie-calibration-report.json` |
| 两路联合换版回放 | `tmp/fusion-snapshot-20261125/ml-pe-factorial-report.json` |
| 融合后校准回放 | `deliverables/LMSYS 概率后处理复核与接续.md` |
| 第三批复核 | `tmp/fusion-snapshot-20261125/ml-pe-calibration-placement/task-panel-check.json` |
| 串行测速回执 | `deliverables/kaggle-ml-pe-joint/offline-validation.json` |
| 串行预览验收 | `deliverables/kaggle-ml-pe-joint/production-validation.json` |
| 并行预览验收 | `deliverables/kaggle-ml-pe-parallel/production-validation.json` |
| 提交回执 | `deliverables/kaggle-ml-pe-latest/submission-receipt.json` |
| 预览验收 | `deliverables/kaggle-ml-pe-latest/production-validation.json` |
| 运行说明 | `deliverables/kaggle-ml-pe-joint/README.md` |
| 提交回执 | `deliverables/kaggle-ml-pe-joint/submission-receipt.json` |
| 冻结协议 | `deliverables/kaggle-ml-pe-parallel/production-protocol.json` |
| 提交回执 | `deliverables/kaggle-ml-pe-parallel/submission-receipt.json` |
| 工作区交接 | `planning/thread_handoff/FUSION_HANDOFF.md` |
| 新版 25,000 题时间外推 | `deliverables/kaggle-ml-pe-latest/timing-projection.json` |
| 新版 Notebook 组装和回执核对 | `deliverables/kaggle-ml-pe-latest/control.py` |

## 四路融合

| 证据 | 工作区相对路径 |
| --- | --- |
| QLoRA 交接 | `planning/thread_handoff/GEMMA4_QLORA_HANDOFF.md` |
| 双微调外部确认 | `tmp/qwen-r-f0-pair/external-confirm-report.json` |
| ML 训练重叠审计 | `tmp/fusion-snapshot-20261125/four-way-external-ml-audit-report.json` |
| 纯 ML 复核包 | `deliverables/ml-58964621-review/README.md` |
| 研究题组清单 | `tmp/fusion-snapshot-20261125/four-way-165k-external/manifest.json` |
| 固定融合评分 | `tmp/fusion-snapshot-20261125/four-way-165k-external/four-way-pilot-report.json` |
| 高门控复核 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/confirm/report.json` |
| 低门控复核 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/low-confirm/report.json` |
| 平局赔率复核 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/tie-odds/confirm/report.json` |
| 评分入口 | `tmp/fusion-snapshot-20261125/four-way-165k-external/score_pilot.py` |
| 签名回执 | `tmp/fusion-snapshot-20261125/four-way-165k-external/score-signed-receipt.json` |
| 冻结规则 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/gate-freeze.json` |
| 复核签名回执 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/confirm/signed-receipt.json` |
| 冻结规则 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/low-confirm/gate-freeze.json` |
| 复核签名回执 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/low-confirm/signed-receipt.json` |
| 冻结规则 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/tie-odds/tie-odds-freeze.json` |
| 复核签名回执 | `tmp/fusion-snapshot-20261125/four-way-165k-external/tie-gate/tie-odds/confirm/signed-receipt.json` |
| 工作区交接 | `planning/thread_handoff/FUSION_HANDOFF.md` |
| 双微调 F0 对照 | `tmp/qwen-r-f0-pair/comparison.json` |
