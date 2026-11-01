# GPU Laptop Handoff

> Prepared: 2026-11-02  
> Baseline commit: `db9d28f`  
> Repository: `https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena`

This is the entry point for continuing the project on the second laptop. The new
machine has an RTX 4060 Laptop GPU, 16 GB system memory, and an i9-13980HX.

Before changing code on the new machine, ask the local Codex to read this file,
`PROJECT_PLAN.md`, and `EXPERIMENTS.md`.

## 1. Current project state

The repository is beyond setup. The following work is complete:

- downloaded and audited the 57,477-row training set;
- generated a canonical-prompt, stratified five-fold manifest;
- implemented class-prior, TF-IDF, and 80-feature LightGBM baselines;
- implemented cross-fitted temperature calibration and prior blending;
- built and validated a three-row candidate submission;
- implemented a synthetic S2BT prototype with exact A/B exchange consistency.

Current real-data reference:

| Model | Prompt-grouped OOF log loss | Accuracy |
| --- | ---: | ---: |
| Class priors | 1.097227 | 0.3491 |
| TF-IDF + calibration | 1.088213 | 0.3826 |
| Pairwise features + LightGBM | 1.024732 | 0.4768 |
| **Pairwise features + LightGBM + calibration** | **1.024502** | **0.4768** |

The competition test file contains only **three rows**. Do not use the public
leaderboard for model selection. Every experiment must use the same
`data/processed/fold_manifest.csv` and report OOF log loss.

S2BT is not yet a winning model. Its synthetic prototype passed exact symmetry,
but was about `0.0068` worse than a flat model with exchange augmentation. It is
an experimental contribution on real embeddings, not an established final model.

## 2. Clone and verify the CPU path

On the GPU laptop:

```powershell
git clone https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena.git
cd HKU-FITE3010-LMSYS-Chatbot-Arena
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
```

Expected test result at handoff: **24 passed**.

Next, verify the existing LightGBM reference before installing large models:

```powershell
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/train_lgbm_baseline.py
python scripts/calibrate_oof.py `
  --oof data/processed/oof_lgbm_features.csv `
  --output data/processed/oof_lgbm_features_calibrated.csv `
  --metrics reports/lgbm_feature_calibrated_metrics.json
```

Expected:

- 57,477 training rows;
- 51,209 canonical prompt groups;
- 5 folds with roughly 11.4k-11.7k rows each;
- LightGBM OOF log loss `1.024732`;
- cross-fitted calibrated OOF log loss `1.024502`;
- a valid local candidate at
  `submissions/lgbm_features_calibrated.csv`.

The first LightGBM run builds 80 cached features and takes about two minutes on
the original machine. Later runs reuse `data/processed/pair_features.npz`.

## 3. Kaggle access

Competition data and credentials are not in Git.

1. Sign in to Kaggle on the new machine and accept the competition rules.
2. Create an access token in Kaggle account settings.
3. Place it at `%USERPROFILE%\.kaggle\access_token`.
4. Run `python scripts/download_data.py`.
5. Verify the files against `data/README.md` and `data/manifest.sha256`.

Do not copy a token into the repository, chat, issue, notebook output, or Git
history. The download script supports either `~/.kaggle/access_token` or the
`KAGGLE_API_TOKEN` environment variable.

Expected data:

```text
data/raw/
├── train.csv              # 57,477 rows, 175.64 MiB
├── test.csv               # 3 rows
└── sample_submission.csv  # 3 rows
```

## 4. Install the GPU stack

The base requirements deliberately do not install PyTorch. From the activated
virtual environment, install the CUDA wheel first:

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-gpu.txt
python scripts/check_gpu.py --require-cuda --min-vram-gb 6
```

If the new machine has a newer compatible NVIDIA driver, the current PyTorch
index may also be used. Record any version change in `EXPERIMENTS.md`.

The GPU check must report:

- `torch.cuda.is_available() == True`;
- the RTX 4060 Laptop device;
- at least 6 GiB VRAM;
- a successful FP16 matrix multiplication.

Do not install random CUDA toolkits separately. Use the CUDA runtime bundled with
the PyTorch wheel unless a concrete dependency error requires otherwise.

## 5. Hardware-aware rules

The laptop has 8 GB-class GPU VRAM and 16 GB system memory. Treat both as limits.

- Start with frozen embeddings before cross-encoder fine-tuning.
- Use `max_length=512` or less for the first Transformer experiment.
- Use batch size 2-4 with gradient accumulation, mixed precision, and gradient
  checkpointing when needed.
- Close other GPU applications before training.
- Screen a new architecture on one fixed train/validation split before running
  five folds.
- Run full 5-fold training only for a candidate that has already improved the
  one-split screen.
- Never commit weights, Hugging Face caches, raw data, or embedding caches.
- Put model weights and embeddings under ignored directories such as
  `artifacts/models/` and `artifacts/embeddings/`.

## 6. Next experiments

### E1: Frozen embedding + S2BT

Branch: `exp/gpu-embedding-s2bt`

1. Encode prompt, response A, and response B with a frozen MiniLM model.
2. Cache per-side embeddings under `artifacts/embeddings/`.
3. Fit the existing S2BT interface on the fixed folds.
4. Compare against:
   - calibrated pairwise LightGBM;
   - flat three-class on the same embeddings;
   - flat three-class with exchange augmentation.
5. Report OOF log loss and exact exchange error.

Promotion rule: S2BT must improve the reference by at least `0.005` OOF log loss
and the prompt-grouped bootstrap 95% interval must exclude zero. Smaller gains
may be reported as analysis but should not replace the reference.

### E2: Small cross-encoder

Branch: `exp/gpu-transformer-small`

Start with `microsoft/deberta-v3-small` or an equivalent model that fits
comfortably in 8 GB VRAM. Use a two-sided/exchange-consistent training scheme and
truncate inputs to 512 tokens for the first screen. Compare on one fixed fold
before spending time on full cross-validation.

### E3: Final calibration and blend

Fit calibration only on out-of-fold data. Keep the calibration protocol
cross-fitted, then fit final parameters on all OOF rows only after model
selection. The three-row test set is for submission mechanics, not tuning.

## 7. Collaboration and Git

- `main` must remain runnable.
- Use `exp/<topic>` for model experiments and `feat/<topic>` for reusable code.
- Record every meaningful run in `EXPERIMENTS.md` with commit, fold, model,
  OOF score, runtime, and conclusion.
- Keep large generated outputs out of Git.
- Open a focused pull request and ask for one review before merging.
- The current roles are @Hungry-M as modeling lead and @UssCuriosity as
  feature/analysis lead; confirm the split on the new machine before parallel
  work.

Recommended first commands on the new machine:

```powershell
git switch -c exp/gpu-embedding-s2bt
python -m pytest
python scripts/check_gpu.py --require-cuda --min-vram-gb 6
```

## 8. Handoff completion checklist

- [ ] Repository cloned on the GPU laptop.
- [ ] CPU tests pass.
- [ ] Kaggle token is stored outside the repository.
- [ ] Data hashes match `data/README.md`.
- [ ] Fixed fold manifest reproduces 57,477 rows and 51,209 groups.
- [ ] LightGBM reference reproduces `1.024732` raw and `1.024502` calibrated.
- [ ] CUDA is available and the FP16 GPU smoke test passes.
- [ ] Experiment branch is created and pushed.
- [ ] First GPU result recorded in `EXPERIMENTS.md`.
