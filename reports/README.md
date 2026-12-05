# Reports

This directory stores the two-page report source, final PDF, figures, and
leaderboard evidence.

The [PE reproducibility index](pe_reproducibility.md) records the scored
Notebook, prompts, data splits, pinned model IDs and related training runs.

The `route/fusion` branch delivers ML + PE and evaluates the four-way blend. The `route/qlora` branch owns the Gemma + Qwen R 25:75 dual-QLoRA delivery, inference optimization, and distillation. Fusion uses the frozen dual probabilities as the four-way reference.

- [ML＋PE 交付与总结](ml-pe-delivery.md)
- [四路融合交付与总结](four-way-fusion-summary.md)
- [详细融合实验](fusion.md) · [分组协议](grouping.md) · [工作区证据索引](fusion-evidence.md)

- [Selective review on F0](agent_selective_review.md)

The final report must cover:

- problem and data;
- validation protocol;
- baseline and final method;
- novelty and ablation results;
- calibration and error analysis;
- failed attempts and final submission rationale.
