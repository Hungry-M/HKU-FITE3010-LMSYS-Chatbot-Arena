# Notebooks

Use notebooks for exploration and final presentation, not as the only source of
reusable logic.

Before merging:

- run the notebook from top to bottom;
- keep output size small;
- move reusable functions into `src/arena/`;
- record data and split versions;
- ensure no private paths or credentials remain.

## Selective review experiments

The [reproduction guide](../reports/agent_selective_review.md) covers the inputs,
locked cohorts, CPU replay and pinned model assets.

| Notebook | Experiment |
| --- | --- |
| [evaluate_preference_agent_f0.ipynb](evaluate_preference_agent_f0.ipynb) | Confirm generic reread on 1,024 F0 prompt groups using the order-disagreement gate. |
| [evaluate_react_f0.ipynb](evaluate_react_f0.ipynb) | Compare topic prompts, evidence review and controls on separate general and tool-eligible samples. |
| [qwen_r_cross_t4.ipynb](qwen_r_cross_t4.ipynb) | Screen seven short rubrics and confirm one fixed candidate on independent F0 groups. |

The notebooks bundle the code used to freeze each historical run. For a fresh
lock from the current code, use `scripts/build_agent_kaggle_notebook.py` or
`scripts/build_react_f0_notebook.py` with `--work` pointing to the corresponding
prepared run directory. These builders write the new notebook into that
directory. `scripts/build_qwen_cross_notebook.py` builds the short-rubric
notebook from the current checkout.

## LLM fine-tuning notebook standard

The first Qwen and Gemma notebooks should use the same F0 data, training
objective, and scoring code. Keep the model-specific setup together so the
next notebook can reuse the rest of the pipeline.

### Data and scoring

- Use the original 55k competition data and the locked split in
  [`configs/ml_v1.json`](../configs/ml_v1.json). Reuse `make_development_split`
  from [`arena.development`](../src/arena/development.py). Filter out the
  final holdout before applying the development fold masks. F0 has 30,483
  training rows and 15,439 validation rows. Use the competition's human
  labels and leave the final holdout out of tuning and scoring.
- Feed both models the same retained question and answer text. Use each
  model's tokenizer and check that the entire input fits within 1,024 tokens,
  including formatting and special tokens. Apply A/B swaps to training rows
  after splitting, with probability 0.5 and a fixed seed. Swap the winner
  label along with the answers and keep ties as ties.
- Train with a three-class sequence classification head and cross-entropy.
  Return one probability row per validation ID in `winner_model_a`,
  `winner_model_b`, `winner_tie` order. Use
  [`arena.metrics.multiclass_log_loss`](../src/arena/metrics.py) on the aligned
  rows. The frozen LightGBM E1 scored **1.035162** on this F0 validation set
  ([experiment log](../EXPERIMENTS.md#ml-v1-development-results)). Use the
  original A/B order for the first score and report any swap-averaged score
  separately.

### Shared starting configuration

Use QLoRA with frozen 4-bit NF4 weights and double quantization. Train the
LoRA adapters and the three-class head. Start with rank 16, alpha 32, dropout
0.05, AdamW at `1e-4`, weight decay `0.01`, effective batch size 16, and seed
42. Warm up for the first 5% of optimizer updates and then decay the learning
rate linearly. Use the same training row budget and optimizer update budget
for the initial full F0 comparison, capped at one epoch.

Put the model ID and revision, dependency versions, compute dtype, padding,
target modules, and classification head name in the notebook's setup. Keep
shared data and scoring code in `src/arena/`. Check that each model pools the
last valid token in a mixed-length batch. Record any model-specific changes
so tuned runs can be compared separately. A LoRA versus QLoRA experiment
should use the same checkpoint, adapter settings, data, and update budget.

### First handoff

Push a runnable short-run notebook before starting the full F0 run. Include
the commit, run instructions, model and dependency versions, GPU model, peak
GPU memory, elapsed time, and optimizer update count. The short run must:

1. Check the F0 row counts, input lengths, and probability column order.
2. Complete at least one optimizer update with finite loss. Verify nonzero
   gradients and a parameter change in both the active classification head
   and the LoRA adapters.
3. Save and reload the adapter **and** classification head with the pinned
   base model. In evaluation mode, compare probabilities on the same inputs
   before and after reload. Report the maximum absolute difference and the
   tolerance used.

Keep raw samples, per-row predictions, model weights, and credentials out of
the repository. Share the configuration and aggregate short-run results.

### Gemma 4 E4B implementation

Open [the Gemma 4 E4B QLoRA notebook](train_gemma4_e4b_qlora_smoke.ipynb)
for the pinned environment, F0 audit, and one-update short run. On Kaggle,
import the notebook, attach the LMSYS competition input, and enable Internet
for dependency and model downloads. The notebook embeds its repo sources,
defaults to FP16 on GPU 0 of the T4 x2 session, and writes to `/kaggle/working`.
The CPU audit and GPU run are disabled by default. Set `GPU_COUNT = 2` and
`RUN_GPU_SMOKE = True` to launch single-node DDP with one process per card.
At microbatch 1, each of the two workers accumulates 8 batches before one
optimizer update, keeping the effective batch at 16. The receipt records
global training throughput, a digest of the training sample order, and
per-GPU peaks. Worker 0 evaluates and saves the adapter and classification head.
On the HKU GPU Farm, use the same notebook with your own Python environment
and `LMSYS_TRAIN_CSV`. Run DDP inside one allocation with two visible GPUs.
Regenerate after changing the embedded sources with
`python scripts/build_gemma4_smoke_notebook.py`. Confirm the Qwen tokenizer
revision and share the input encoder before comparing scores.

### Full Gemma F0

The full run uses the same pinned Gemma model, shared text encoder, NF4 setup,
and A/B/tie classifier as the smoke notebook. The command trains one epoch on
all 30,483 training rows and scores all 15,439 validation rows in their
original answer order. Each worker processes one example at a time. The
effective batch is 16 and the final update uses the remaining three examples.
The final holdout stays outside both stages.

From the repository checkout, run the CPU audit with the original CSV. The
audit reads and verifies the data, prints the epoch plan, and exits before
importing Torch or loading a model.

```bash
export PYTHONPATH=src
export LMSYS_TRAIN_CSV=/path/to/original/train.csv
python -m arena.gemma4_f0_cli --gpus 2
```

For a CUDA run, use the Python and package versions in the smoke notebook.
Use `--gpus 1` with Python for one GPU, or use the following command inside a
single allocation with two visible GPUs. The default dtype is FP16. Choose
`--dtype bf16` only for a new run on a BF16-capable allocation. On Kaggle, run
these commands from a checkout, point `LMSYS_TRAIN_CSV` at the mounted
competition CSV, and put the run directory under `/kaggle/working`.

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
  --module arena.gemma4_f0_cli --train --gpus 2 --output checkpoints/gemma4-f0
```

Set `--max-updates-this-run` to end a segment after that many successful
updates. Each segment ends with a checkpoint. The default checkpoint interval
is 25 updates and can be changed with `--checkpoint-every`. Resume with the same
output directory, GPU count, and dtype by adding `--resume`. Use the same code,
model revisions, split, dependency versions, and tokenizer files. The schedule
is reconstructed from the saved update number and the original epoch plan.
The snapshot environment variables from the smoke notebook can point to local
copies of those pinned revisions.
`latest.pt` stores LoRA, the classification head, AdamW, the AMP scaler, and CPU
and CUDA RNG state per rank. Keep the output directory on persistent storage.
For Kaggle segments, copy the previous successful version's `latest.pt` into the
new writable run directory before resuming.

After the epoch, `result/receipt.json` records the full F0 validation Log Loss,
the update and row counts, and the configuration. The export in
`result/adapter` contains the LoRA weights and classification head. Per-row
predictions are scored in memory. If interrupted during final evaluation,
resume from the last checkpoint to evaluate again without more updates.

### F0 adapter inference and E1 comparison

Run inference with the saved adapter from the full F0 experiment and the pinned
Gemma environment. Each row is predicted once in A/B order and once in B/A order
on the same locked validation set. Store probabilities outside the repository.

For each order (`ab` and `ba`), run the following from an allocation with two GPUs.
Set `ORDER`, `LMSYS_TRAIN_CSV`, `ADAPTER`, and `OUTPUT` before running.

```bash
export PYTHONPATH=src
mkdir -p "$OUTPUT"
python -m torch.distributed.run --standalone --nproc-per-node=2 --max-restarts=0 \
  --module arena.gemma4_f0_inference predict --train-csv "$LMSYS_TRAIN_CSV" \
  --adapter "$ADAPTER" --order "$ORDER" --work-dir "$OUTPUT/shards"
python -m arena.gemma4_f0_inference collect --train-csv "$LMSYS_TRAIN_CSV" \
  --order "$ORDER" --work-dir "$OUTPUT/shards" --output "$OUTPUT/gemma_$ORDER.csv"
```

The B/A export keeps the swapped answer positions. The CPU comparison reverses
those two columns, leaves tie in place, and aligns all rows by ID. It picks
the better Gemma inference variant on F0 and tests five E1 weights
(`0, 0.25, 0.50, 0.75, 1`). The chosen result is a development score.

```bash
python scripts/evaluate_f0_gemma.py e1 --train-csv "$LMSYS_TRAIN_CSV" --output "$OUTPUT"
python scripts/evaluate_f0_gemma.py compare --train-csv "$LMSYS_TRAIN_CSV" --output "$OUTPUT"
```

The comparison writes `f0-inference-result.json` with aggregate scores. The
original-order Gemma score and the frozen E1 score must reproduce their F0
references within tolerance.

### F1 Gemma confirmation

`arena.gemma4_f1_cli` uses the locked development split, selecting fold 1 for
validation and the other development folds for fitting. It retains the F0
model, QLoRA settings, seed, precision and effective batch size. From a fresh
output directory, training initializes the adapters and classifier on the
pinned base. One epoch covers 30,577 training rows in 1,912 updates. The
worker without a real row in the final update contributes a zero-weight
backward pass so both ranks synchronize.

Run the CPU audit with `python -m arena.gemma4_f1_cli --train-csv "$LMSYS_TRAIN_CSV"`.
For training use the same torchrun command and setup as full F0, substituting
`arena.gemma4_f1_cli` and a fresh persistent F1 output directory. Use
`--max-updates-this-run` and `--resume` for segments. A resume requires a
checkpoint from this F1 run.

The final `result/receipt.json` reports `f1_validation_log_loss` over 15,345
rows. For each validation row, average the original A/B probabilities with
the B/A probabilities after swapping the two winner columns back. The final
holdout remains outside training and evaluation.

### Qwen3.8-9B-Distill comparison

Use the [portable Qwen F0 notebook](train_qwen_9b_distill_f0.ipynb) for the
locked audit, the one-update QLoRA check, and the resumable full F0 run.
It includes the same input budget, data split, effective batch, optimizer
schedule, and original A/B scoring used for Gemma. Follow the run order and
record the Qwen attention targets and kernel path from the receipt.
Regenerate with `python scripts/build_qwen_f0_notebook.py`.

## LMSYS baseline submission candidate
`submit_lgbm_baseline.ipynb` is generated by
`python scripts/build_kaggle_notebook.py`. The generator embeds the repository's
data validation, pairwise feature, and submission validation functions so the
notebook can run with internet disabled. Regenerate it after changing any of
those source files; the synthetic test checks that the embedded code stays in
sync.

The notebook uses the model parameters in `configs/ml_v1_m4.json`. It trains
the uncalibrated E1 LightGBM on the full competition training set and predicts
every row in the supplied test set. It finds the competition data in Kaggle's
current or legacy mount and writes `/kaggle/working/submission.csv`. For offline verification,
`LMSYS_INPUT_DIR` and `LMSYS_WORKING_DIR` can point at local directories.
A synthetic test checks dynamic row counts and probability class ordering.

The signed M4 target check executed all five code cells offline in 66.96
seconds. It trained on 57,477 rows and verified the three output rows against
the official public test sample and sample submission. The temporary CSV was
removed after validation.

The original signed local check uses the pinned Notebook from the M4 commit.
Kaggle Notebook v2 uses the mount lookup above and was accepted as late
submission `58339239`. Confirm with the course staff which late-submission
record and screenshot they accept for grading.

## E1 with Arena 140k v1

`submit_e1_arena140k.ipynb` is the source for independent Kaggle late
submission `58346705`. It keeps the baseline feature and model cells, and
adds the 107,581-row audited Arena 140k v1 extension at fit time. The
private Notebook ran on CPU with network access disabled. Its attached
input contains the numeric feature matrix and labels from the public Arena
release. See [data preparation and offline verification](../data/README.md#offline-kaggle-comparison)
to regenerate the attachment and Notebook locally.

The original 55k Notebook and late submission `58339239` stay available
as the controlled baseline. See [recorded scores](../EXPERIMENTS.md#arena-140k-data-ablations).

## Expanded E1 with character TF-IDF/SVD

`submit_e1_arena140k_char_svd.ipynb` fits the frozen E1 LightGBM on the original
57,477 competition rows and the 107,581 audited Arena 140k v1 rows. It extends
E1's 80 features with 32 character SVD coordinates for each of Prompt, A, and B.
The vocabulary comes from the same seeded 4,096-row training subset used in the
ablation. IDF and SVD are refit on the full submission training corpus and reused
to transform every scoring row. The notebook verifies the training attachment
digest and checks the output against the scoring test IDs.

Generate the training attachment with `scripts/prepare_e1_char_svd_submission.py`
using the original 55k CSV, audited 140k v1 CSV and time assignments from the ablation
bundle. Alternatively, `scripts/build_e1_char_svd_preparation.py` generates a
separate private preparation notebook and a selection attachment for the pinned
public Arena release. Only the preparation notebook needs network access. Its
numeric `.npz` output and digest report stay outside Git. Generate the offline
submission notebook with `python scripts/build_e1_char_svd_notebook.py
--attachment-sha256 <digest>`. On Kaggle, attach the competition files and the
numeric training input, and disable internet access. For a local run, use
`LMSYS_INPUT_DIR`, `LMSYS_CHAR_SVD_FEATURES`, and `LMSYS_WORKING_DIR`.

The checked-in notebook pins the attachment produced by
[training preparation v1](https://www.kaggle.com/code/hungrym/fite3010-e1-char-svd-training-preparation/versions/1).
Its [scoring notebook](https://www.kaggle.com/code/hungrym/fite3010-lmsys-e1-55k-plus-140k-char-svd)
uses the preparation output as an input with internet disabled.

## Weighted expanded E1 with character TF-IDF/SVD

`submit_e1_arena140k_char_svd_weighted.ipynb` is generated by
`python scripts/build_e1_char_svd_weighted_notebook.py`. Its [freeze](../configs/ml_v1_e1_char_weighted.json)
pins the two training CSV digests, the character settings and the M4 E1 model.
The vocabulary uses 4,096 official training rows with seed 42. IDF and SVD fit
on the combined 165,058 rows. The LightGBM weights are 1 for official rows and
0.5 for external rows before normalization to mean 1.

Mount the competition data and one audited `train-extension.csv` from the
[Arena 140k v1 preparation](../data/README.md#additional-arena-releases).
Run with Internet disabled and CPU enabled. For local execution, set
`LMSYS_INPUT_DIR`, `LMSYS_EXTENSION_CSV` and `LMSYS_WORKING_DIR`. Scratch
defaults to the working directory. `LMSYS_SCRATCH_DIR` can point to an existing
directory on a drive with more free space. Preparation checks available disk
space before counting and before allocating the projection. The temporary
training features are removed, and the notebook writes `submission.csv` in the
working directory. The older character notebook uses its original pinned
numeric attachment.

The signed target-machine check on 2026-11-21 executed all seven code cells in
843.5 seconds. It fitted 165,058 rows with 176 features and verified the three
official public test rows against `sample_submission.csv`. Their ID order,
probability columns and row sums passed. These rows serve as a format check.

### Answer-order averaging

Generate `submit_e1_arena140k_char_svd_weighted_swap.ipynb` with
`python scripts/build_e1_char_svd_weighted_notebook.py --swap-average`. It uses
the same weighted training inputs and [a separate inference freeze](../configs/ml_v1_e1_char_weighted_swap.json).
For each test row, it predicts both answer orders with the same model, maps the
second set of class probabilities back to the original order, then averages.

The signed target-machine check completed all eight code cells on 2026-11-21
in 375.8 seconds. The 165,058-row fit used 176 features. For the three public
test rows, the ID order and probability columns matched `sample_submission.csv`.
The maximum probability difference after swapping both answers and realigning
the outputs was `5.6e-17`.

### Both-order training

Generate `submit_e1_arena140k_char_svd_weighted_augmented.ipynb` with
`python scripts/build_e1_char_svd_weighted_notebook.py --augment-orders`.
Use the same input files as above. The notebook fits the character projection
on the 165,058 battles, then fits LightGBM on two orientations per battle.
Each orientation uses half the original weight. The notebook scores both
orders and averages after aligning the probability columns. The [freeze](../configs/ml_v1_e1_char_weighted_augmented.json)
records the development and time-validation evidence.

The signed target-machine check passed on 2026-11-21 in 901.9 seconds. It
verified all 330,116 training orientations, the weight sum, and all three
official public sample rows. The maximum answer-exchange error was `5.6e-17`.

## Cross-data E1 probability blend

Generate [the offline notebook](submit_e1_char_cross_data_blend.ipynb) with
`python scripts/build_e1_char_svd_blend_notebook.py`. Attach the competition
files, the audited `train-extension.csv`, and the audited
`arena100k-outside-window.csv`. The [freeze](../configs/ml_v1_e1_char_cross_data_blend.json)
pins each CSV digest and the E1 model parameters. The 165,058-row and
259,975-row models share the official vocabulary and fit separate IDF and SVD
parameters. They each train and predict in both answer orders. The notebook
averages their aligned probabilities and writes `submission.csv`.

For a run outside Kaggle, set `LMSYS_INPUT_DIR`, `LMSYS_EXTENSION_CSV`,
`LMSYS_ARENA100K_CSV` and `LMSYS_WORKING_DIR`. The working directory is also
the default scratch directory. Use `LMSYS_SCRATCH_DIR` to choose a different
existing directory. The notebook checks for at least 10 GiB of free scratch
space and checks the actual projected size again before each fit. The
training CSVs and temporary arrays stay outside Git.

To build the Compute 2.0 validation bundle, pass `--validation-bundle` with
an output path to the generator. Run its `run_e1_char_svd_blend_notebook_check.py`
entry against the competition's public format sample. The returned report
includes parent row counts and normalized weights, the input and notebook
digests, the maximum probability-sum and answer-exchange errors, and memory
measurements. The target already stages the audited increment under
`FITE_DATASET/data-release-v1/arena100k-outside-window.csv`.

The signed target check for the original projection passed on 2026-11-23
in 711.2 seconds. It fitted
330,116 and 519,950 answer orientations and verified all three public
sample IDs and the submission column order. The maximum probability-sum
error was `1.11e-16`, and the maximum answer-exchange error was zero.
The training process peaked at 11.94 GiB resident memory. System available
memory reached a minimum of 181 MiB during the 260k projection.

The current notebook stages the normalized sparse matrix in batches. A
matched Kaggle Linux F0 run reproduced both parents and the blended Log Loss
exactly at 1.019812. Main-process peak RSS fell from 16.29 to 9.99 GiB.
The offline [Kaggle Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-lmsys-e1-cross-data-blend/versions/1)
produced late submission `58760096` with Public Log Loss `1.00650` and
Private Log Loss `1.06130`.

### 90/10 sparse character candidate

Generate [the separate notebook](submit_e1_char_sparse_blend.ipynb) with
`python scripts/build_e1_char_svd_blend_notebook.py --sparse-character`. The
[sparse freeze](../configs/ml_v1_e1_char_sparse_blend.json) pins the parent
configuration digest and the classifier's five passes, 512-row batches,
regularization, seed, and 10% probability weight. It uses the same three
training snapshots as the equal blend and keeps character counts on disk.
The two parent models and the sparse classifier score both answer orders.
For an offline sample check, set `LMSYS_VERIFY_SWAP=1` and
`LMSYS_WRITE_REPORT=1` to report the maximum exchange error and peak RSS.

### 45/45/10 sparse character and word candidate

Generate [the candidate notebook](submit_e1_char_word_sparse_blend.ipynb)
with `python scripts/build_e1_char_svd_blend_notebook.py --sparse-words`.
It uses the same three inputs and two LightGBM parents. The
[word freeze](../configs/ml_v1_e1_char_word_sparse_blend.json) pins the
original sparse freeze and the rules for fitting the word unigram and bigram vocabulary.
The sparse branch runs offline, fits IDF on its training rows, and applies
the same vocabulary to both answer orders at inference. Use the same
environment variables and the `--validation-bundle` option above to reproduce
the public sample check.

The signed Compute 2.1 check passed on November 24, 2026. It trained on the
three frozen inputs and verified the IDs and column order of all three public
sample rows. The largest probability-sum and answer-order errors were both
zero. The run took 766.3 seconds and peaked at 7.53 GiB in the main process.

Kaggle late submission `58830231` scored **1.00527 Public** and **1.05999
Private**. Both scores improved over `58760096` by 0.00123 and 0.00131,
respectively. [Scored Kaggle Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-lmsys-e1-character-and-word-sparse-blend/versions/1)

### 45/45/10 streamed softmax candidate

Build the [standalone notebook](submit_e1_char_word_streamed_softmax.ipynb)
with `python -m scripts.build_e1_char_svd_blend_notebook --streamed-softmax-freeze configs/ml_v1_e1_char_word_streamed_softmax.json`.
The [candidate freeze](../configs/ml_v1_e1_char_word_streamed_softmax.json)
pins the scored word configuration and the F1 evidence. The replacement
sparse head uses the same character and word features and the same 10%
blend weight. It fits the joint three-class L2 objective with one answer
orientation staged on disk. The training report records both SciPy's
convergence state and the gradient and objective stability checks.

The signed Compute 2.1 full CPU check passed on November 26, 2026. The sparse
head reached the preset stability criteria at step 117 on 165,058 rows.
All three public sample IDs and column names matched, with zero probability
sum and A/B exchange errors. The candidate has passed offline validation.
The Kaggle score above belongs to the OvR word freeze.

### Streamed softmax with blocked 260k SVD

Build the [standalone notebook](submit_e1_char_word_streamed_softmax_blocked_svd.ipynb)
with `python -m scripts.build_e1_char_svd_blend_notebook --streamed-softmax-freeze configs/ml_v1_e1_char_word_streamed_softmax.json --blocked-svd-freeze configs/ml_v1_e1_char_word_streamed_softmax_blocked_svd.json`.
The [projection freeze](../configs/ml_v1_e1_char_word_streamed_softmax_blocked_svd.json)
pins the F0 comparison and activates blocked reads for the 260k factorization.
The full CPU validation checks the two parent projection modes, sample IDs and
probabilities, A/B symmetry, and the frozen streamed solver.

The signed full-data run `0c204ea258e34db9987e872f9b272d4e` completed in
31 minutes 59 seconds. Main-process peak working set was 5.26 GiB and the
lowest system memory available was 3,240 MiB. Its three-row public probability
CSV matched the previous streamed notebook byte for byte.

The frozen streamed head was also verified on F0, F1, F2, and the independent
2025 time split. At 45/45/10 its row-weighted development loss was 1.013472
across 45,922 rows, with a paired improvement of 0.000226 over the scored
OvR configuration. The independent time loss improved by 0.000177. See the
[experiment log](../EXPERIMENTS.md#streamed-softmax-validation-across-three-folds-and-time).

### Streamed softmax with fixed tie probabilities and calibrated A/B probabilities

Build the [standalone notebook](submit_e1_char_word_streamed_softmax_fixed_tie.ipynb)
with `python -m scripts.build_e1_char_svd_blend_notebook --streamed-softmax-freeze configs/ml_v1_e1_char_word_streamed_softmax.json --blocked-svd-freeze configs/ml_v1_e1_char_word_streamed_softmax_blocked_svd.json --decisive-freeze configs/ml_v1_e1_char_word_streamed_softmax_fixed_tie.json`.
The [calibration freeze](../configs/ml_v1_e1_char_word_streamed_softmax_fixed_tie.json)
keeps the 45/45/10 tie probability for each row and gives the streamed sparse
head 24.04% of conditional A/B probabilities. It pins the blocked SVD parent freeze and
the independent temporal calibration report.

The signed full-data CPU check `e8ff53f72c2f4a788ca75060b983da82` completed
in 28 minutes 42 seconds. All three public sample tie probabilities matched
the prior blocked-SVD notebook exactly. The largest A/B probability change
was 0.012555. Probability-sum and answer-swap errors were zero.

Kaggle late submission `58964621` scored **1.00450 Public** and **1.05917
Private**, improvements of 0.00077 and 0.00082 over the OvR word freeze
`58830231`. [Scored Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-lmsys-e1-streamed-softmax-fixed-tie/versions/1)

Use the checked-in Notebook to replay the scored payload. Its SHA-256 is
`bd52b4278be3d7c9e4357adae068fc933712749a1d45cadab2e1c31273e292b4`.
The build command embeds the current source tree, including later validation
and projection helpers, so a fresh build can have a different digest.
