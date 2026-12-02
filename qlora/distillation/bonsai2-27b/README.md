# Bonsai 2 27B → Qwen R 9B

教师为 [Bonsai 2 27B `143800`](../../bonsai2-27b/README.md)，学生用 [Qwen R 9B 原适配器](../../qwen-r-9b/README.md)。同预算的人工硬标签对照与教师软标签组沿用训练输入和更新数。两版早期正式计分用了不同推理组批，教师信号的独立收益来自同题训练对照。

| 训练轮 | 训练／验证与结果 | 权重与部署 |
| --- | --- | --- |
| 先导 `144344` | 教师训练清单内 4,096 题，256 步。0% 教师纯人工硬标签和 50% 教师三类软概率，各用 1,024 道官方 F0 和 1,024 道外部开发验证。[训练锁](receipts/pilot-lock.json) · [回执](receipts/pilot-train.json) | 硬标签权重 `c42428eb`，1,536 双序宽批 `59080797` 为 **0.87666／0.96308**。混合权重 `45777805`，原 Qwen 双序组批 `59105763` 为 **0.87561／0.96343**。[硬标签回执](receipts/pilot-hard-submission.json) · [混合回执](receipts/pilot-soft-submission.json) |
| 第二轮 | 8,192 题，512 步。同一批官方 F0 和 Arena 100k 各 4,096 题，比较 0%、25%、50% 教师三类软概率。独立 F0／外部各 2,048 道。[题单](receipts/round-2-lock.json) · [复算](receipts/round-2-scores.json) | 回执记录 Farm 实验臂和适配器摘要。 |
| 第三轮 | 原 8,192 题与 512 步，比较 1,536-token 硬标签和人工胜负题上 25% 条件 A/B 蒸馏；新 F0 1,536 道、外部 768 道。[题单](receipts/round-3-lock.json) · [复算](receipts/round-3-scores.json) | Farm 适配器按训练回执和实验臂取回。 |
| 第四轮 `145309` | 从第二轮硬标签 9B 续训，以其平局软概率为共同目标，比较 0%／25% Bonsai 条件 A/B。原 8,192 题、512 步，已用过的开发 F0 3,584／外部 2,816。[题单](receipts/round-4-lock.json) · [复算](receipts/round-4-scores.json) | 25% 权重 `86e09b9b`，1,280 双序宽批双 T4 外推 8:23:11。公开样例最近回执为 12 月 2 日 19:53。[验收](receipts/round-4-wide-1280-t4.json) · [预览回执](receipts/round-4-wide-1280-preview.json) |

训练入口 [目标与题单准备](source/distill_bonsai.py)、[学生 worker](source/distill_student.py) 和 [教师打分 worker](source/distill_teacher_worker.py) 使用对应 Farm 的预锁定训练目标文件。权重为 PEFT 两文件，部署在 Kaggle 的私有输入 `fite3010-qwen-r-hard-144344-inputs`、`fite3010-qwen-r-distill-144344-sample-inputs` 和 `fite3010-qwen-r-distill-145309-inputs`。模型和运行时挂载按 Notebook 配置固定。[硬标签正式 Notebook](notebooks/fite3010-qwen-r-hard-144344-wide-scoring.ipynb) · [先导混合正式 Notebook](notebooks/fite3010-qwen-r-distill-144344-exact-late.ipynb) · [第 4 轮计时](notebooks/fite3010-qwen-r-distill-145309-wide-1280-t4.ipynb) · [第 4 轮评分入口](notebooks/fite3010-qwen-r-distill-145309-wide-1280-late.ipynb)
