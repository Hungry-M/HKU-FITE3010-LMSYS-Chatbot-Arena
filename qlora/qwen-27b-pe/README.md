# 早期 Qwen3.8-27B 四位提示裁判

上游型号为 `Qwen/Qwen3.8-27B`。实跑文件是 [ggml-org/Qwen3.8-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) 的 `Qwen3.8-27B-Q4_K_M.gguf`，固定修订 `c1869413dece09109e55b7dcc2c77ef382b0d0bd`。冻结权重、在双 T4 上按层分片。先用控制题检查 A/B/平局的直接分数，再用 32 道 F0 开发题核对。Log Loss 1.1102，外推 25,000 道官方题约 21.9 小时，由此暂停本路径。[开发集复算](receipts/f0-paired.json) · [按长度计时](receipts/prefill-audit.json)

[权重固定 Notebook](notebooks/qwen27b-weights.ipynb) · [运行时 Notebook](notebooks/qwen27b-runtime.ipynb) · [冻结模型诊断](notebooks/qwen27b-diagnostic.ipynb) · [后期 Bonsai 2 27B 教师](../bonsai2-27b/README.md)
