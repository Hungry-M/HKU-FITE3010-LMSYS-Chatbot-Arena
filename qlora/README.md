# FITE3010 QLoRA、融合、推理提速与蒸馏

`route/qlora` 汇总训练代码、离线 Notebook、模型与数据版本、计分回执和权重入口。发布于 2026-12-02，计分更新至 2026-12-03。训练记录中的人类投票、已封存标签、逐题预测和权重通过文件清单中的授权来源获取。

| 路线 | 复现入口 | Kaggle Public／Private Log Loss |
| --- | --- | --- |
| Gemma 4 E4B IT | [55k、扩量 F0/F1、短题组批](gemma-e4b/README.md) | 扩量 `58681505`，**0.89455／0.97643** |
| Qwen R 9B | [三阶段训练、权重和原版推理](qwen-r-9b/README.md) | 同起点学生及硬标签对照见蒸馏 |
| 25% Gemma＋75% Qwen R | [完整双序、部分补序、配平单序](fusion-25-75/README.md) | 配平单序 `59081277`，**0.87737／0.96609** |
| 早期四位 Qwen3.8-27B | [冻结底模的提示裁判和双 T4 计时](qwen-27b-pe/README.md)；提示路线另见 [route/prompt-engineering](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/tree/route/prompt-engineering) | F0 抽样小测 |
| 后期 Ternary Bonsai 2 27B | [教师专用 LoRA、动态解包、原生 CUDA](bonsai2-27b/README.md) | 教师用官方 F0 与外部开发集评估 |
| 蒸馏与同预算对照 | [监督定义与两套教师／学生](distillation/README.md) | 25:75 学生 1,280-token 双序 `59256044`，**0.87631／0.96876**；1,024-token `59197842`，**0.87827／0.97083**；[Bonsai 第四轮 25% 条件 A/B](distillation/bonsai2-27b/README.md) `59269451`，**0.87758／0.96363**；Bonsai 先导混合软标签 `59105763`，**0.87561／0.96343**；先导硬标签对照 `59080797`，**0.87666／0.96308** |

## 数据与评分口径

- 竞赛 `train.csv` 共 **57,477** 条人工投票，简称 55k。锁定 F0 用 **30,483** 条训练、**15,439** 条验证。另有 F1 **15,345** 条与 F2 **15,138** 条开发题，项目最终留出 **11,555** 条继续封存。扩量 Gemma 使用清洗后的 140k 投票，Qwen R 和 Bonsai 教师的外部续训用 100k 投票。题单、数据修订和 SHA-256 见 [数据复现 Release](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/arena-datasets-repro-v1) 和 [训练数据 Release](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/arena-training-data-v1)。
- 开发集 Log Loss 按各路线指定的题单计算。对照采用同题预测，必要时按规范化 Prompt 做配对重采样。竞赛 `test.csv` 的公开 3 题用于验证文件格式。late submit 在 Kaggle 隐藏集上重跑 Notebook，返回 Public／Private。25,000 题用时为开发集外推。按 9 小时创建的评分 Notebook 使用禁网双 T4。[竞赛数据](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data)

## 取得资产与运行

1. 先阅读对应路线和所选 Notebook 的挂载要求。`receipt` 中的权重摘要对应实际提交版，较新的推理改动有独立 Notebook 和回执。[团队 Release 资产及摘要](release-assets.json)
2. 官方部署优先打开各路线链接的已验 Kaggle 版本。用本仓库 Notebook 复跑时，复用其已登记的数据集、Model、Notebook 依赖和运行镜像。团队私有 Release 和 Kaggle 资源需要相应权限。
3. 在仓库根目录运行 `python qlora/verify_artifacts.py` 核对版本快照。在已有项目 CPU 依赖下运行 `python -m pytest`。CUDA 路径的依赖和基模修订沿用 Notebook 的固定运行环境。分支 CI 可执行 CPU 检查，GPU 结果引用各路线归档回执。

逐题软目标、部分中间训练日志与适配器仍在授权的 Farm 或 Kaggle 存储。模型快照与回执只能复原已经归档的阶段。原始 Qwen R 继续训练的私有阶段入口、以及 Bonsai 个别 Farm 数据准备辅助脚本，需要持有者提供原工件。
