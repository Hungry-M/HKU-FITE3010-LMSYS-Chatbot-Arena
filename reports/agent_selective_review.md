# Selective review on F0

The selective-review experiments use Arena Qwen 9B at 1,536 tokens. Both passes
score the answers in A/B and B/A order, restore the class labels, and average the
two distributions. A fixed gate triggers when the original prompt's aligned
top classes differ. The reviewed prediction blends the first pass and the
second pass equally. In the evidence experiment, the second pass can check JSON
validity and requested fields, list lengths, explicitly named literals, or
omitted answer spans. The topic classifier uses word and character TF–IDF on the
user prompt.

## Report results

The **order-disagreement confirmation** used 1,024 held-out F0 prompt groups on
dual T4s. The gate reviewed 187 groups (18.26%). Log loss decreased from
0.897220 to 0.896577. The paired change was −0.000642 (95% CI
[−0.001178, −0.000112]). The [agent profile](../configs/preference_agent.json)
selects this policy. [Confirmation receipt](preference_agent_f0_metrics.json)

The **topic and evidence comparison** used two separate F0 cohorts on an RTX
4060 Laptop GPU. The same original-prompt gate controlled every gated policy.
The topic audit classified 66 of 100 prompts correctly and got 15 of 30
specialized routes right.

| Policy | General loss (1,024) | General forward time (s) | Tool-eligible loss (55) | Tool-eligible forward time (s) |
| --- | ---: | ---: | ---: | ---: |
| Original prompt | 0.907357 | 2015.67 | 0.814855 | 266.02 |
| Topic prompts | 0.905790 | 2057.06 | 0.807916 | 282.19 |
| Evidence review | 0.907069 | 2380.73 | 0.815898 | 340.18 |
| Topic prompts and evidence review | 0.905708 | 2427.48 | 0.812470 | 366.52 |

The gate triggered 161 general items and 13 tool-eligible items. Two of the
general reviews and all 13 tool-eligible reviews used evidence. On the general
sample, the combined policy added 20.4% forward time and changed log loss by
−0.001649 (95% CI [−0.004211, +0.000875]). Evidence review versus generic
review changed loss by +0.000030 (95% CI [−0.000043, +0.000135]).
Times cover model forwards. For the paired intervals, the archived runner
resamples paired losses by row. The sample lock admits one row per normalized
prompt group. [Full results and controls](react_f0_metrics.json)

An earlier [192-group prompt screen](qwen_r_screen.json) selected the
material-errors prompt. On the independent [512-group confirmation](qwen_r_confirm.json),
using it on every item changed loss from 0.849625 to 0.846812 (95% CI for
the change [−0.006059, +0.000381]). The prompt-screen release files contain the
aggregate receipt and topic audit. The screen's raw prediction shards were
unavailable in the local archive.

## Input data and archived predictions

- Download the [Agent F0 reproduction Release](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/agent-f0-repro-v1).
  Check the archive digest against the attached `SHA256SUMS`. Extract it into a
  working directory. Its internal manifest covers the archived member files.
- Download the competition CSV to `data/raw/train.csv` using the
  [data instructions](../data/README.md). It contains 57,477 rows and uses
  SHA-256 `0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2`.
  The [F0 split](../configs/ml_v1.json) specifies 30,483 fit and 15,439 validation
  rows. The experiment seed is 42.
- Use the [Qwen R adapter Release](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/qwen-r-arena16k-4acfef26af)
  and the base revision pinned in [the model loader](../src/arena/qwen_r_model.py)
  for fresh inference. The archive contains cohort IDs, topic labels, numeric
  predictions, audit observations and scoring receipts. Retained dialogue
  windows are represented by hashes. Omitted-text audits retain span offsets,
  and can be regenerated from the official CSV.

## Recompute the reported results on CPU

Install the repository requirements and set `$archive` to the extracted Release
directory. Use a working copy because the runners write their summaries there.
`recorded-source` contains the source pinned by the original locks.

```powershell
$archive = (Resolve-Path ./agent-f0-repro-v1).Path
$train = (Resolve-Path data/raw/train.csv).Path
$source = Join-Path $archive 'recorded-source'
$routing = Join-Path $archive 'artifacts/qwen-routing'
$react = Join-Path $archive 'artifacts/react-f0'

python "$source/scripts/run_qwen_r_review.py" finalize --train $train --history "$routing/history/qwen-f0-review-1024-ids.csv" --router-dir "$routing/topic-v2" --output "$routing/review-confirm"
python "$source/scripts/run_react_f0.py" summarize --train $train --out $react
```

The first command recomputes the generic-review confirmation from the two
512-row shards. The second recomputes both cohorts and the controls from the
recorded model and reference predictions. To reproduce the exploratory replay
of the earlier 512 groups, use the same review runner with `replay --train
$train --cache "$routing/kaggle-confirm" --output "$routing/review-confirm"`.

## Rerun inference

- [Order-disagreement notebook](../notebooks/evaluate_preference_agent_f0.ipynb)
  and [evidence-review notebook](../notebooks/evaluate_react_f0.ipynb)
  bundle the frozen cohorts and scoring source. Attach the official CSV and
  the adapter from the releases above. Run on Kaggle T4 with internet access
  to fetch the pinned base and Python dependencies. The evidence-review
  notebook uses two T4s. Its archived timing was recorded separately on the
  local RTX 4060 Laptop GPU.
- [Short-rubric notebook](../notebooks/qwen_r_cross_t4.ipynb) runs the smoke,
  screen and confirmation on T4s. Mount the archived
  `history/qwen-f0-review-1024-ids.csv` as `historical_f0_ids.csv` for independent
  confirmation. The notebook journals progress and resumes from saved shards.
- For a fresh local evidence run from the current source, extract the Release's
  `artifacts/qwen-routing/` into the same path in your checkout. Restore the
  reviewed annotations and prepare a new run directory. The new lock records
  the current source SHA-256 values.

```powershell
$work = 'artifacts/qwen-routing'
$out = 'artifacts/react-f0-rerun'
$snapshot = 'artifacts/models/qwen-base'
$adapter = 'artifacts/models/qwen-r'
python scripts/restore_agent_router_annotations.py --train $train --topics "$work/reviewed-topics.csv" --lock "$react/lock.json" --output "$work/annotations.reviewed.csv"
$inputs = @('--train', $train, '--out', $out, '--snapshot', $snapshot, '--adapter', $adapter)
python scripts/run_react_f0.py prepare @inputs
python scripts/run_react_f0.py smoke @inputs
python scripts/run_react_f0.py all @inputs
python scripts/run_react_f0.py reference @inputs
python scripts/run_react_f0.py summarize @inputs
```

The [Kaggle notebook builders](../notebooks/README.md#selective-review-experiments)
package a run directory for T4. For Windows, the RTX 4060 inference used a
tensor-by-tensor BF16 checkpoint reader before the same NF4 quantization.
Run `scripts/run_react_f0_windows.py smoke @inputs` and
`scripts/run_react_f0_windows.py all @inputs` for that single-file snapshot
layout. The recorded inference used PyTorch 2.10.0+cu128, Transformers 5.9.0,
PEFT 0.19.1, bitsandbytes 0.49.2, Accelerate 1.13.0, tokenizers 0.22.2, and
safetensors 0.8.0.
