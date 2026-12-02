# FITE3010 提示词工程复现索引

PE 交付为 **Gemma 4 12B IT 冻结模型、零示例直接取分＋有监督概率校准**。Kaggle 晚提交 `58939834` 的 Public／Private Log Loss 为 **1.01479／1.08421**。[交付 Notebook 原件](../notebooks/submit_gemma12_direct_pe.ipynb) · [Kaggle v1](https://www.kaggle.com/code/hungrym/fite3010-gemma-12b-direct-pe-late-submission/versions/1) · [完整配置与计分回执](../configs/pe_submission_58939834.json)

离线复现使用 Kaggle 比赛输入和已暂存的 `hungrym/fite3010-gemma-12b-qat-assets`、`hungrym/fite3010-qwen-llama-cpp-cuda-assets` Notebook 输出。后者提供 Gemma 也使用的 llama.cpp 和 CUDA 运行时。模型权重、运行时、最终提示文本和 Notebook 的 SHA-256 见交付配置。

## PE 实际运行过的模型

| 模型 | 实际模型 ID、权重与固定版本 | 用途与结果 |
| --- | --- | --- |
| GPT-6.1 Sol | 云端运行档 `gpt-6.1-sol`，推理强度 `xhigh`。归档标识为服务模型 ID | V0/V1 同题筛选及新 144 题 F0 复验。V1 在 144 题为 0.9836，用来建立人类投票判别提示。 |
| Gemma 4 12B IT QAT | [`google/gemma-4-12B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/tree/29d097773436b69ff9feafd636ab4cf873786537)，`gemma-4-12b-it-qat-q4_0.gguf`，修订 `29d097773436b69ff9feafd636ab4cf873786537` | 144 题原生推理、短推理、推理后读出、零示例直接读出及后续提示词消融。正式交付为直接读出档。 |
| Qwen3.8-9B-Distill Q4_K_M | [`empero-ai/Qwen3.8-9B-Distill-GGUF`](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill-GGUF/tree/760121cd70bb4c36b2b5ec58eb765e0df5987efe)，`Qwen3.8-9B-Q4_K_M.gguf`，修订 `760121cd70bb4c36b2b5ec58eb765e0df5987efe` | 冻结权重提示词筛选，4,096 道 F0 题直接取分 Log Loss 1.09042。另做 144 题全原文、截断、原生推理和直接取分，以及标签词元和模板诊断。 |
| DeepSeek-R1-0528-Qwen3-8B Q4_K_M | [`unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF`](https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF/tree/eb48357c179d34dbf515983f798dfb8752a0f261)，`DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf`，修订 `eb48357c179d34dbf515983f798dfb8752a0f261` | 同一 4,096 题直接取分为 1.53648，约 99.09% 预测为平局。随后与 Qwen 9B、Gemma 12B 做 144 道原生与直接读出同题对照。 |
| Qwen3.8-27B Q4_K_M | [`ggml-org/Qwen3.8-27B-GGUF`](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/c1869413dece09109e55b7dcc2c77ef382b0d0bd)，`Qwen3.8-27B-Q4_K_M.gguf`，修订 `c1869413dece09109e55b7dcc2c77ef382b0d0bd` | 32 道 F0 诊断题，双 T4 禁网按层分卡，对照原生写概率和 A/B/T 直接取分。直接取分外推 25,000 题约 21.9 小时，保留为部署排查。 |

这五个 PE 配置的模型权重均冻结。Qwen 9B 和 DeepSeek 型号中的 Distill 标记属于上游权重来源。下节记录本项目实际训练的分类器和蒸馏学生。Qwen2.5 系列出现在早期选型草案中。以上运行表按可核对的实验回执列出。[PE 实验与同题分数](prompt_engineering.md) · [全套历史提示词](../prompts/pe-history.json)

## 项目训练记录与跨路线对照

| 路线和训练产物 | HF 底模与修订 | 训练、开发评估与证据 |
| --- | --- | --- |
| Gemma 4 E4B IT 扩量 QLoRA＋三分类头 | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c)，`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | F0 的 30,483 条官方训练行＋107,581 条清洗后 Arena 140k，共 138,064 条。2,048 tokens、rank 16、alpha 32、有效批量 16、seed 42，F0 开发 15,439 题按两序平均。正式 Kaggle `58681505` 为 0.89455／0.97643。 |
| Qwen R 9B QLoRA＋三分类头 | [`empero-ai/Qwen3.8-9B-Distill`](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill/tree/0934f3d2327ff2df2197495278c4c46ae5a56bd9)，`0934f3d2327ff2df2197495278c4c46ae5a56bd9` | 官方 F0 训练侧 30,483 行 → Arena 100k 16,384 行 → 官方训练侧复训 4,096 行。共 50,963 次样本计入、46,867 个唯一 ID；最后阶段 1,024 tokens、rank 16、alpha 32、学习率 `1e-5`、256 步。双序评估 F0 15,439 题为 0.890800，外部 4,096 题为 0.978911。[Qwen R 适配器与训练回执](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/qwen-r-arena16k-4acfef26af) |
| Ternary Bonsai 2 27B QLoRA＋三分类头，Farm `143800` | [`prism-ml/Ternary-Bonsai-2-27B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/839bd57023c1558945afea70a74fa83c054f35f9)，`Ternary-Bonsai-2-27B-PTQ1_0.gguf`，`839bd57023c1558945afea70a74fa83c054f35f9` | 用同一登记的 30,483／16,384／4,096 行做三阶段训练，1,024 tokens、rank 16、alpha 32。1,536-token 双序在 F0 15,439 题为 0.871451、外部 4,096 题为 0.959821。另有 PTQ1_0、PQ2_0 和 C++ 吞吐试验。该训练模型用于产生教师概率。[Bonsai 适配器、三阶段训练回执及推理代码](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/bonsai2-27b-qlora-farm143800-9ada9d6c) |

训练分类器复用按轮排列 `Question / Response A / Response B` 的固定输入，并从三分类头读出概率。做双序时先把 B/A 的 A/B 两列换回竞赛的原顺序，再平均三类概率。Qwen R 用 Gemma E4B tokenizer 作共同截断的参考，参考 tokenizer 和参与前向的模型分别记录。Bonsai 的发布包包含该次运行的 tokenizer、输入编码器和权重摘要。[分类器输入模板](../prompts/classifier-rendering.json) · [分词与截断实现](../src/arena/llm_f0.py) · [结构化训练记录、固定参数与回执路径](pe_training_records.json)

## 本项目的两条蒸馏路线

| 路线 | 教师 | 学生、监督与数据 | 开发评估和交付记录 |
| --- | --- | --- | --- |
| Bonsai → Qwen R | Farm `143800` 的 Bonsai 2 27B PTQ1_0＋训练完成的 LoRA 和三分类头，教师用 1,536 tokens、A/B 双序。教师概率分片来自 `144343`、`144790`。 | 学生为同版本 `empero-ai/Qwen3.8-9B-Distill@0934f3d2327ff2df2197495278c4c46ae5a56bd9` 加项目适配器。`144344` 先导从原 Qwen R 起步，用 2,048 题官方训练侧＋2,048 题 Arena 100k 训练侧，各 256 步，硬标签对照与 50% 教师。`144791` 扩至两源各 4,096 题、512 步，比较 0%／25%／50% 教师。`144933` 复用 8,192 题，只蒸馏人工有胜方题的条件 A/B，另设硬标签长输入对照。`145309` 从第二轮硬标签适配器起步，用硬标签版的平局概率作锚，试 0%／25% 条件教师，1,024 训练 tokens、512 步。 | 先导确认 F0／外部各 1,024，第二轮各 2,048，第三轮 1,536／768，第四轮复用此前开发题的并集，共 3,584／2,816 道，和训练组零重叠。已计分先导硬标签 `59080797` 为 0.87666／0.96308，50% 蒸馏 `59105763` 为 0.87561／0.96343。第四轮 25% 教师外部开发 Log Loss 为 0.967967，部署状态以独立回执为准。[先导硬标签 Notebook](https://www.kaggle.com/code/hungrym/fite3010-qwen-r-hard-144344-wide-scoring/versions/1) · [先导蒸馏 Notebook](https://www.kaggle.com/code/hungrym/fite3010-qwen-r-distill-144344-exact-late/versions/1) |
| Gemma＋Qwen R 25:75 → Qwen R | **25% Gemma 4 E4B IT 扩量分类器＋75% Qwen R 9B 分类器**。每个教师成员先做完整双序，再逐类混合三类概率。 | 学生同样为 `empero-ai/Qwen3.8-9B-Distill@0934f3d2327ff2df2197495278c4c46ae5a56bd9`，从原 Qwen R 适配器续训。使用官方 F0 开发中已有折外教师概率的唯一 Prompt 组，排除外部评估同组。目标为 50% 人类标签＋50% 双教师软概率。先导 4,096 题／256 步，后续比较 4,096 题重复两遍和 8,192 题一遍，均为 512 步。 | 先导外部 1,024 题；512 步在共同外部 2,048 题对照。正式学生用重复组 `144698`，1,024-token 双序提交 `59197842`，Public／Private 0.87827／0.97083。配平单序融合提交 `59081277` 为 0.87737／0.96609。[学生 Notebook](https://www.kaggle.com/code/hungrym/fite3010-2575-student-1024-double-late/versions/1) · [配平融合 Notebook](https://www.kaggle.com/code/hungrym/fite3010-gemma-qwen-r-25-75-balanced-late/versions/1) |

两条蒸馏路线部署时均只运行各自的 9B 学生。教师、学生底模、适配器摘要、训练样本来源、开发题数和训练超参数可以从 [训练记录 JSON](pe_training_records.json) 逐项核对。Bonsai 各轮的原作业、日志和输入锁在项目工作区 `tmp/qwen27b-qlora-audit/distill-*`。双教师蒸馏的原始训练锁、分组分数和部署计时在 `tmp/qwen-r-f0-pair/qwen-distill-pilot`、`tmp/qwen-r-f0-pair/qwen-distill-512` 和 `deliverables/25-75-fusion/README.md`。这些工作区目录由各路线持有。GitHub 的 Bonsai Release 提供教师的 A/B/C 阶段训练回执及推理代码，原始运行日志、学生逐题预测和权重由对应作业或发布包保管。[项目数据与概率归档 Release](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/arena-datasets-repro-v1)

## 训练、开发和测试数据

- **官方基准**为 Kaggle LMSYS Chatbot Arena `train.csv` 的 57,477 条人工投票。源 SHA-256 为 `0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2`。按规范化 Prompt 划出开发 F0／F1／F2，分别 15,439／15,345／15,138 条，项目封存最终留出 11,555 条。交付 Notebook 推理时读取 Kaggle 挂载的 `test.csv` 并按 ID 写三列概率，公开样例三行用于部署验收，Public／Private 来自 Kaggle 的隐藏评测。[Kaggle 数据](https://www.kaggle.com/competitions/lmsys-chatbot-arena/data) · [分割配置](../configs/ml_v1.json)
- **PE 拟合与验证**使用 F0 独立 144 个早期题组拟合提交版平局和条件 A/B 的概率参数。模型权重冻结。F0 48／144／4,096 题用于模型和提示词选择，F1 用于提示词与校准复验，F2 用于直接取分、三示例、平滑、概率分量和题型提示的独立开发对照。`144346`、`144688` 各 512 题与拟合 144 题的规范化 Prompt 两两零交集。拟合题单存于工作区 `tmp/lmsys-sol144-20261119/control/gold.json`，完整回放和隔离核验存于 `deliverables/kaggle-pe-gemma12-direct/calibration-components.json`。
- **外部训练与评估**按路线使用 Arena 100k 或 140k。Qwen R 和 Bonsai 用项目锁定的 16,384 道 Arena 100k 训练题及独立 4,096 道外部开发题。Gemma E4B 用清洗后的 107,581 条 Arena 140k 扩展训练。25:75 双模型共同外部确认从 4,096 中排除与 Gemma 训练同组的 11 题，得到 4,085 题。[三份原始数据的 HF 镜像固定版本](https://huggingface.co/datasets/UssCuriosity/fite3010-lmsys-training-data/tree/f4007b7680870839aa568f19c6eb589e5604e6aa) · [清洗训练集 Release](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/arena-training-data-v1) · [题单、训练阶段与归档概率](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/arena-datasets-repro-v1)

## PE 提示词与改进路线

1. GPT Sol 的 V0/V1 建立投票判别口径。把题意、实质性交付差异和三类概率要求迁移到本地模型，比较写概率、直接读出和原生思考。历史提示文件包含云端 V0/V1、三模型初筛、144 题本地原生与直接取分、Qwen 27B 双 T4 的原生与直接取分文本。[历史提示词](../prompts/pe-history.json)
2. Gemma 12B 短推理路线固定完整对话、512 推理 tokens 和 896 总输出 tokens，试共享推理后读出、紧凑输入、两步概率、对称问法、置信锚点、等义改写和平局判据。历史文件按实验键保存变体正文。历史文件另保存检索示例的包装文本和长题提醒。检索与示例选择的执行入口在项目工作区 `tmp/lmsys-pe-gemma-examples-20261122/run.py` 及其 `retrieval.py`。该阶段的推理设置与完整记录见 [短推理配置](../configs/pe_gemma12b.json) 和 [PE 实验报告](prompt_engineering.md)。
3. 正式版转为 Gemma 12B 零示例直接取分，完整原文和原 A/B 方向，llama.cpp `b12375`，按 A/B/T 三个词元读出分数。在写 `submission.csv` 之前，用独立平局校准和条件 A/B 温度校准合成最终概率。[最终提示词原文](../prompts/gemma12b-direct-v1.txt) · [实际输入布局、读出和后处理代码](../notebooks/submit_gemma12_direct_pe.ipynb)
4. 96 题三示例小测增加 **0.00726** Log Loss、耗时增加 **10.5%**。512 题独立回放中，1% 底线、固定 50:50 平滑、F0 有监督校准分别为 **1.33008、0.98293、0.96129**。另 512 题的原提示、通用提醒、题型提醒为 **1.04172、1.03284、1.03393**，两条提醒的总体 95% 配对区间跨零。锁定的三示例包装和题型提醒正文见 [历史提示词](../prompts/pe-history.json)。两批 512 题的冻结逐题概率回放支持保留提交版两项校准。
