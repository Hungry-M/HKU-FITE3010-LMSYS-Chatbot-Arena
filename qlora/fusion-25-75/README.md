# 25% Gemma＋75% Qwen R 9B

使用 [扩量 Gemma E4B](../gemma-e4b/README.md) 与 [Qwen R 9B](../qwen-r-9b/README.md) 的固定底模及适配器。完整教师每个模型各做两序，将反序概率恢复到原列序后平均，三类分别按 0.25／0.75 加权。在 F0 15,439 题选权重，另取共同外部 4,085 题确认。完整双序分别是 0.883512 和 0.970905。[F0 配对](receipts/f0-weights.json) · [外部数据审计](receipts/external-data-audit.json) · [外部确认](receipts/external-fusion.json)

| 优化 | Notebook 与结果 |
| --- | --- |
| 完整双序和近等长组批 | [完整双序](notebooks/full-double.ipynb) · [宽批 Farm 同题](receipts/wide-batch-farm.json) |
| Qwen 部分补序 | [40%](notebooks/budget-40.ipynb) · [45%](notebooks/budget-45.ipynb) · [各档成本及质量](receipts/partial-tta-t4.json) |
| 两路配平单序及冻结校正 | [双 T4 预检](notebooks/balanced-preflight.ipynb) · [本地评分 Notebook](notebooks/balanced-late.ipynb) · [Kaggle v1](https://www.kaggle.com/code/hungrym/fite3010-gemma-qwen-r-25-75-balanced-late/versions/1) |

正式版每题按 ID 哈希固定 A/B 方向，两路分别在显示顺序上校正条件胜负和平局 logit。矩阵用 1,024 道 F0 的同模型双序概率拟合，独立外部 1,024 题验证。恢复原 A/B 列后再按原权重融合。双 T4 基础外推 7:51:40，加 15% 运行余量 9:01:01。`59081277` 已完成 9 小时配置下正式计分，Public 0.87737、Private 0.96609。[拟合与验证](receipts/single-order-fit.json) · [冻结参数](receipts/frozen-calibration.json) · [双 T4 回执](receipts/balanced-t4.json) · [正式成绩](receipts/balanced-scores.json)

融合后的概率单独回放过平局校准和条件 A/B 校准。分组隔离为 F0 冻结 1,024 道、外部拟合 512 道、外部确认 512 道，正式交付沿用原冻结方案。[概率校正回放](receipts/probability-replay.json) · [蒸馏学生](../distillation/fusion-25-75/README.md)
