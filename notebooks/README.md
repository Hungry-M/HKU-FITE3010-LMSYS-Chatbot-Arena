# Notebooks

Use notebooks for exploration and final presentation, not as the only source of
reusable logic.

Before merging:

- run the notebook from top to bottom;
- keep output size small;
- move reusable functions into `src/arena/`;
- record data and split versions;
- ensure no private paths or credentials remain.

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
