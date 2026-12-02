# 完整 25:75 教师 → Qwen R 9B

教师是 25% 扩量 Gemma 4 E4B IT＋75% Qwen R 9B 的完整双序。学生使用同一 R 初始权重。先导从官方 F0 教师验证归档抽取 4,096 道唯一 Prompt，转为学生训练题，外部 1,024 道用作学生验证。256 步比较 0% 教师的人工硬标签和 50% 人工硬标签＋50% 教师三类软标签。训练 1,024 tokens、有效 batch 16。[先导题单锁](receipts/pilot-supervision-lock.json) · [先导结果](receipts/pilot.json)

512 步固定 50% 教师，重复组 `144698` 用 4,096 道两遍，扩量组 `144697` 用 8,192 道一遍。外部同题 2,048 道，单序 0.971677／0.971854，重复组双序 0.965608。题单生成使用 F0 的两路归档概率，对齐标签后按 Prompt 排除外部验证组，固定 seed `20261127`。训练 Notebook 模板从有权限的外部 Kaggle 挂载读取 `supervision.csv` 并校验 `TRAIN_TARGET_SHA`。每个模板首格列出 mount 后缀；训练和验证数据需按题单锁获取。[训练锁](receipts/512-comparison-lock.json) · [监督来源](receipts/512-supervision-lock.json) · [重复模板](notebooks/train-repeat-template.ipynb) · [扩量模板](notebooks/train-expand-template.ipynb) · [训练源码](source/qwen_distill_worker.py)

两组权重均为 PEFT `adapter_model.safetensors`＋`adapter_config.json`，重复组权重 `9c35b8fa`、扩量组 `7a5115e1`。已部署的重复组挂载为私有 Kaggle `hungrym/fite3010-2575-student-144698-adapter`。扩量及早期对照的适配器通过团队工作区或 Farm 工件按摘要取回。[重复训练](receipts/repeat-train.json) · [扩量训练](receipts/expand-train.json) · [Kaggle 挂载校验](receipts/repeat-adapter-mount.json)

| 版本 | 结果 |
| --- | --- |
| 学生双 T4 1,536／1,280 | 开发 1,024 道，1,280 Log Loss 0.996725，基础外推 8:35:26，加余量 9:51:57。[Notebook](notebooks/student-context-t4.ipynb) · [计时](receipts/context-t4.json) |
| Farm 1,280／1,152／1,024 | 同题对照，1,024 相对 1,280 分词加前向缩短 11.44%，Log Loss +0.000027。条件外推 8:44:53，加 15% 稳态余量。[同题对照](receipts/context-farm.json) |
| 学生完整双序 1,024 | 已完成 9 小时配置，`59197842` 为 0.87827／0.97083。[评分 Notebook](notebooks/student-1024-late.ipynb) · [计分](receipts/1024-scores.json) |
| 学生完整双序 1,280 | 同一 `144698`，`59256044` 已在 9 小时配置下完成，Public／Private **0.87631／0.96876**。[评分 Notebook](notebooks/student-1280-late.ipynb) · [计分](receipts/1280-scores.json) |

两份学生提交只改上下文上限。1,280 比 1,024 的 Public／Private Log Loss 分别低 **0.00196／0.00207**。学生的双序是在同一个模型上平均两次推理结果；配平单序融合是两模型各跑一次后分别校正和加权。1,280 学生的 Public 低于配平融合，Private 则高 **0.00267**。[推理分工与三版正式提交](../../fusion-25-75/README.md#kaggle-正式提交对照)
