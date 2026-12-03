# Qwen3.8 9B

项目底模为 `empero-ai/Qwen3.8-9B-Distill`，固定修订 `0934f3d2327ff2df2197495278c4c46ae5a56bd9`。历史回执中的 R 指团队的分类适配器 `4acfef26af`。按 Empero 模型卡，底模名中的 `Distill` 来自上游以 Qwen3.8 2.4T A95B 为教师，在 Qwen3.5-9B 架构上用教师生成的推理轨迹训练。 [Empero 模型卡](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill#model-overview) · [团队后续蒸馏](../distillation/README.md)

榜单上的硬标签续训 `59080797` 从团队分类适配器继续训练 256 步，4,096 道题的目标均为人工投票，训练目标中 Bonsai 教师权重为 0%。它是 Qwen3.8 9B 的监督续训版，同时作为 Bonsai 先导实验的同预算对照。Public／Private 为 **0.87666／0.96308**。 [训练锁](../distillation/bonsai2-27b/receipts/pilot-lock.json) · [计分回执](../distillation/bonsai2-27b/receipts/pilot-hard-submission.json)

从 30,483 条官方 F0 训练样本开始，再学习 16,384 条 Arena 100k，最后回放 4,096 道官方 F0 题，共 50,963 次计入和 46,867 个唯一 ID。末段用 rank 16、alpha 32、NF4／FP16、学习率 `1e-5`、1,024 tokens、有效 batch 16、256 次更新。F0 15,439 题用 1,536-token A/B 双序平均，Log Loss 0.890800。原始训练入口为 [便携 F0 Notebook](../../notebooks/train_qwen_9b_distill_f0.ipynb)。R Release 的回执记录末段，三阶段题单、F0 与外部逐题预测由数据包提供。[R 权重 Release](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/qwen-r-arena16k-4acfef26af) · [早期 F0 适配器](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/qwen-f0-adapter-89b4cb7674) · [末段回执](receipts/r-final-stage-train.json) · [数据复现](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/arena-datasets-repro-v1)

原版推理每题 1,536 tokens、双序，运行文件 [原发布推理](source/qwen_r_published_infer.py) 与 [附件指纹](receipts/r-original-notebook.json) 对应。双 T4 加速保留同一适配器，尝试近等长批与固定 token 预算；同模型各做首序、反序，也可选只补部分反序。[底模资产 Notebook](notebooks/pinned-base.ipynb) · [双 T4 组批 Notebook](notebooks/batch-benchmark.ipynb) · [组批报告](receipts/batch-benchmark.json) · [顺序预算 Notebook](notebooks/order-budget.ipynb)

[固定的 R 训练运行源](notebooks/pinned-r-training-source.ipynb) 对应末段回执的 Notebook SHA-256，并为 Bonsai 训练脚本提供同版编码模块。
