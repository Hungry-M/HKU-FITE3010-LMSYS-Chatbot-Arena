# LMSYS Fusion Evaluation

The fusion route evaluates ML + PE, two QLoRA models, and the four-way blend. Each comparison uses probabilities for the same validation questions and reports Log Loss together with training and inference cost.

| Candidate | Components | Comparison |
| --- | --- | --- |
| ML + PE | Expanded character-SVD LightGBM and frozen Gemma 12B short-reasoning V1 | Each component alone, with the 50:50 blend as the fixed candidate and 75:25 as a comparison |
| Dual QLoRA | Gemma 4 E4B QLoRA and the delivered Qwen QLoRA checkpoint | Each checkpoint alone, with 75:25, 50:50, and 25:75 as the first fusion weights |
| Four-way | ML, PE, Gemma QLoRA, and Qwen QLoRA | Dual QLoRA, dual QLoRA + ML, dual QLoRA + PE, and ML + PE, all scored on the same rows |

The ML + PE candidate preserves the experiment on limited training compute. The dual QLoRA candidate measures how much each fine-tuned model adds to the other and provides the baseline for testing ML and PE on top. For the four-way candidate, start with a weighted average of the two fixed pair predictions. Try ML + PE group weights of 0%, 10%, 25%, 50%, and 100%. A free four-weight fit on the selection set can then show which components get weight. Verify any incremental gain with frozen weights on an independent development set and measure the cost of running every active component.

Track each model's training data and prompt groups, checkpoint, input order, failed outputs, and predicted probabilities. Join by `sample_id` and `fold`, with columns `p_A,p_B,p_tie` in the original answer order. Use the same preselected rows for each ablation. Fit weights on the selection split, then compare paired Log Loss on the confirmation split. Keep the final holdout sealed.

The first dual QLoRA run can reuse Gemma's 2,048-token expanded F0 predictions. It needs Qwen's same-fold probabilities and training split record. If a model initially covers a defined subset, report every candidate on that same subset. Keep datasets, row-level predictions, and adapters in the experiment cache.
