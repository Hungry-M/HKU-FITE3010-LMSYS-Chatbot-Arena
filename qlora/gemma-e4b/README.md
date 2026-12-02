# Gemma 4 E4B IT

基模为 [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)，修订 `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`。共同裁剪使用 `Qwen/Qwen3.5-9B` 修订 `c202236235762e1c871ad0ccb60c8ee5ba337b9a` 的 tokenizer。分类权重始终使用 Gemma 底模加适配器。[训练配置](receipts/expanded-f0-train.json)

| 版本 | 训练与验证 | 权重和推理 |
| --- | --- | --- |
| 官方 55k F0 | 官方训练折 30,483 条、验证 15,439 条，1,024 tokens | PEFT `ff26d8a8`。[权重摘要](receipts/official-1024-adapter.json) · [离线 Notebook](notebooks/official-1024.ipynb) · [正式成绩](receipts/official-1024-scores.json) |
| 扩量 F0 `141796` | 官方训练折＋清洗 Arena 140k 107,581 条，共 138,064 条。NF4／FP16、rank 16、seed 42、有效 batch 16、2,048 tokens、8,629 步。独立 F0 15,439 题 Log Loss 0.905879 | PEFT `fdad2861`，含 `adapter_model.safetensors` 与 `adapter_config.json`。私有 Kaggle 输入 `hungrym/fite3010-gemma4-expanded2048-inputs`。[权重摘要](receipts/expanded-adapter.json) · [提交 Notebook](notebooks/expanded-2048.ipynb) · [Kaggle v1](https://www.kaggle.com/code/hungrym/fite3010-expanded-gemma-2048-scoring/versions/1) |
| 扩量 F1 | 15,345 道独立 F1 题用于三档扩量及长题研究 | F1 权重与作业沿用 Farm 回执。冻结校准和实际截断到 3,072-token 只作开发对照。[训练回执](receipts/expanded-f1-train.json) · [三档对照](receipts/expanded-f1-comparison.json) · [校准与截断](receipts/f1-calibration-and-context.json) |

早期训练用仓库 [Gemma F0 CLI](../../src/arena/gemma4_f0_cli.py)，扩量复现用 [扩量 CLI](../../src/arena/gemma4_expanded_cli.py)。从项目根目录设置 `PYTHONPATH=src` 后运行 `python -m arena.gemma4_expanded_cli --help`。传入官方 `train.csv` 和 Arena 140k v1 的 `train-extension.csv` 先运行数据审计。启动双卡训练时，用 `torchrun --standalone --nproc_per_node=2 --module arena.gemma4_expanded_cli --train --official-csv <train.csv> --extension-csv <train-extension.csv> --output <output>`。使用对应版本 tokenizer／CUDA 环境，并按训练回执核对输入及步数。延续训练可使用同运行的 `latest.pt` 与 `--resume`。[数据下载与溯源](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/arena-training-data-v1)

推理短题 batch 4 比 batch 1 在 1,024 道开发题上快约 9.8%。共享裁剪实现与吞吐 Notebook 收录于本目录。正式扩量 `58681505` 保留原模板、batch 1、A/B 概率平均。[独立吞吐](receipts/expanded-throughput.json) · [吞吐 Notebook](notebooks/expanded-throughput.ipynb) · [共享裁剪](source/shared_crop.py)
