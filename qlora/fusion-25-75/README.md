# 25% Gemma＋75% Qwen R 9B

使用 [扩量 Gemma E4B](../gemma-e4b/README.md) 与 [Qwen R 9B](../qwen-r-9b/README.md) 的固定底模及适配器。完整教师每个模型各做两序，将反序概率恢复到原列序后平均，三类分别按 0.25／0.75 加权。在 F0 15,439 题选权重，另取共同外部 4,085 题确认。完整双序分别是 0.883512 和 0.970905。[F0 配对](receipts/f0-weights.json) · [外部数据审计](receipts/external-data-audit.json) · [外部确认](receipts/external-fusion.json)

| 优化 | Notebook 与结果 |
| --- | --- |
| 完整双序和近等长组批 | [完整双序](notebooks/full-double.ipynb) · [宽批 Farm 同题](receipts/wide-batch-farm.json) |
| Qwen 部分补序 | [40%](notebooks/budget-40.ipynb) · [45%](notebooks/budget-45.ipynb) · [各档成本及质量](receipts/partial-tta-t4.json) |
| 两路配平单序及冻结校正 | [双 T4 预检](notebooks/balanced-preflight.ipynb) · [本地评分 Notebook](notebooks/balanced-late.ipynb) · [Kaggle v1](https://www.kaggle.com/code/hungrym/fite3010-gemma-qwen-r-25-75-balanced-late/versions/1) |

## 配平、单序校正和双序

- **配平分片**按估计输入长度把长短题分给两张 T4，让两张卡的预计工作量接近。每题的推理方向和概率处理由各自配置决定。同场双 T4 中，单序原分片和配平分片的基础外推分别为 **7:50:26／7:51:40**，这批题上配平分片约慢 1 分 15 秒。[分片计时](receipts/balanced-t4.json)
- **单序校正**按题目 ID 哈希固定每题展示 A/B 或 B/A，Gemma 与 Qwen R 各推理一次。用 1,024 道 F0 的同模型双序概率拟合并冻结两个校正矩阵，分别调整各模型在展示方向上的条件 A/B 和平局 logit。把两路概率恢复到原始列序后，再按 25%／75% 加权。主要提速来自每题两模型合计 **4 次前向减到 2 次**。[拟合与独立外部验证](receipts/single-order-fit.json) · [冻结参数](receipts/frozen-calibration.json)
- **完整双序**让每个模型实际跑 A/B、B/A 各一次，把 B/A 的概率恢复到原列后在模型内平均，再做 25:75 融合。它每题做 **4 次前向**，用于生成蒸馏教师的软标签。在同一批 1,024 道外部开发题上，完整双序 Log Loss **0.951037**，配平单序 **0.957561**，配对差 **+0.006523**，95% 区间 **[+0.000779, +0.012749]**。单序校正在部署时用冻结规律近似双序平均，使融合版能在 Kaggle 的 9 小时配置下完成。[同题质量](receipts/balanced-t4.json) · [蒸馏配方](../distillation/fusion-25-75/README.md)

## Kaggle 正式提交对照

| 版本 | 每题前向 | 提交 | Public Log Loss ↓ | Private Log Loss ↓ |
| --- | --- | --- | ---: | ---: |
| 配平单序融合 | Gemma 和 Qwen R 各一次，分别校正后融合 | `59081277` | 0.87737 | **0.96609** |
| 1,024-token 蒸馏学生双序 | 同一个 Qwen R 9B 学生看两个方向后平均 | `59197842` | 0.87827 | 0.97083 |
| 1,280-token 蒸馏学生双序 | 同一份 `144698` 学生权重，两个方向各跑一次后平均 | `59256044` | **0.87631** | 0.96876 |

三版都在 9 小时配置下完成。1,280 相对同权重 1,024 的 Public／Private 分别改善 **0.00196／0.00207**。相对配平单序融合，1,280 学生的 Public 低 **0.00106**，Private 高 **0.00267**，以 Private 为主时沿用配平单序交付。配平单序双 T4 开发集按 25,000 题基础外推 **7:51:40**，加 15% 运行余量为 **9:01:01**。Kaggle 正式回执提供完成状态和榜分，实际隐藏集用时未单列。[融合计分](receipts/balanced-scores.json) · [1,024 学生计分](../distillation/fusion-25-75/receipts/1024-scores.json) · [1,280 学生计分](../distillation/fusion-25-75/receipts/1280-scores.json)

融合后的概率单独回放过平局校准和条件 A/B 校准。分组隔离为 F0 冻结 1,024 道、外部拟合 512 道、外部确认 512 道，正式交付沿用原冻结方案。[概率校正回放](receipts/probability-replay.json) · [蒸馏学生](../distillation/fusion-25-75/README.md)
