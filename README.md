# FITE3010 Final Project: LMSYS Chatbot Arena

QLoRA training, model assets, fusion, inference speedups, and distillation are indexed in the [QLoRA release guide](qlora/README.md).

Human preference prediction for the LMSYS Chatbot Arena dataset. Given a user
prompt and two anonymous chatbot responses, the task is to estimate the
probabilities that response A wins, response B wins, or the comparison is a tie.
The primary competition metric is multi-class log loss.

The `route/fusion` branch contains the [ML + PE delivery and four-way fusion reports](reports/README.md). The `route/qlora` branch owns the Gemma + Qwen R dual-QLoRA delivery and inference optimization.

> Status: Real-data baselines complete. The calibrated pairwise-feature LightGBM
> has an exploratory 1.024502 OOF log loss: calibration was fitted and scored
> on the same OOF predictions.

The [selective-review experiments](reports/agent_selective_review.md) document the order-disagreement Agent, topic prompts, and evidence tools.

## Project objective

Build a reproducible, well-validated preference model that does more than copy a
public baseline. The planned core contribution is a symmetric two-stage
Bradley-Terry judge (S2BT):

1. estimate the tie probability;
2. model response quality and use a Bradley-Terry difference to estimate the
   winner conditional on a non-tie;
3. enforce A/B exchange consistency;
4. calibrate and blend with a lightweight lexical/behavioral baseline.

The project is graded on Kaggle score, novelty, code quality, and analysis. A
valid submission and credible validation come before leaderboard tuning.

## Repository layout

```text
.
├── configs/          # Reproducible experiment configurations
├── data/             # Data instructions only; competition data is not committed
├── notebooks/        # Final clean notebook(s), not scratch dumps
├── reports/          # Report assets, figures, and leaderboard evidence
├── scripts/          # Command-line entry points
├── src/arena/        # Reusable Python package
├── submissions/      # Generated prediction files are ignored by Git
├── tests/            # Fast unit and schema tests
├── CONTRIBUTING.md
├── EXPERIMENTS.md
├── GPU_HANDOFF.md
└── PROJECT_PLAN.md
```

## Quick start

Python 3.10 or newer is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
```

For the GPU laptop, follow [`GPU_HANDOFF.md`](GPU_HANDOFF.md) before starting a
new experiment.

Validate a generated submission after downloading the competition files:

```powershell
python scripts/check_submission.py `
  --submission submissions/submission.csv `
  --sample data/raw/sample_submission.csv
```

## Data access

1. Sign in to Kaggle and accept the rules for the
   [LMSYS Chatbot Arena competition](https://www.kaggle.com/competitions/lmsys-chatbot-arena).
2. Download `train.csv`, `test.csv`, and `sample_submission.csv`.
3. Place them in `data/raw/` as described in [`data/README.md`](data/README.md).

Competition data, model weights, caches, and generated submissions must not be
committed. See [`.gitignore`](.gitignore).

## Collaboration

- `main` must remain runnable.
- Use `feat/<topic>` for features and `exp/<topic>` for experiments.
- Open a pull request and obtain one review before merging.
- Record every meaningful run in [`EXPERIMENTS.md`](EXPERIMENTS.md).
- Keep the team-facing project plan in
  [`PROJECT_PLAN.md`](PROJECT_PLAN.md) and follow
  [`CONTRIBUTING.md`](CONTRIBUTING.md).

English is the primary language for repository content and deliverables. Local
scratch notes may be written in Chinese and are not committed.

## Prototype status

The first controlled experiment uses prompt-grouped five-fold OOF predictions on
synthetic response embeddings with a known tie/winner mechanism. It is a
structural prototype, not competition evidence.

| Model | OOF log loss | Exchange error | Identical-response A/B bias |
| --- | ---: | ---: | ---: |
| Flat three-class | 0.808007 | 9.91e-02 | 1.07e-01 |
| Flat + exchange augmentation | **0.807184** | **0.00e+00** | **0.00e+00** |
| S2BT | 0.813988 | **0.00e+00** | **0.00e+00** |

S2BT enforces A/B symmetry structurally, but it has not beaten the flat model
with exchange augmentation. It is therefore a candidate for real-data
validation, not the declared final model. Reproduce the experiment with:

```powershell
python scripts/prototype_s2bt.py
```

## ML development protocol

The [ML v1 configuration](configs/ml_v1.json) fixes the prompt hash holdout,
three development folds, and F0 as the common screening fold. Audit the split
first and check that `passed` is true. The audit reports row, group, and class
counts for the holdout and each development partition without fitting a model.

```powershell
python scripts/run_ml_development.py audit --train-csv data/raw/train.csv
python scripts/run_ml_development.py E0 --train-csv data/raw/train.csv
python scripts/run_ml_development.py E1 --train-csv data/raw/train.csv
python scripts/run_ml_development.py E2 --train-csv data/raw/train.csv --output data/processed/ml_v1/f0_e2.json
```

Each experiment fits and scores only on its development F0 partitions and
outputs aggregate JSON. E0 recomputes the fit-side class priors, E1 uses the
80-feature LightGBM baseline, and E2 fits one word TF-IDF vocabulary and IDF on
the fit-side prompt and response fields. E2 keeps the three fields in separate
sparse blocks and evaluates `C = 0.1, 1, 10` sequentially. Check the convergence
flag before comparing candidates. Record the commit alongside the input checksum
and package versions in the output when logging a run.

E1 accepts `--feature-workers` for pair-feature processes and `--model-threads`
for LightGBM. On the i9-13980HX target use the signed `E1_F0_PARALLEL` task,
which sets these to 8 and 16. The CLI defaults are 1 and 4 for other hosts.

The [M2 feature specification](configs/ml_v1_m2_features.md) fixes the
requirements, interactions and reporting subsets. Run E3, E4, E5, E6a and
E6b in order on the same F0 with:

```powershell
python scripts/run_ml_development.py M2 --train-csv data/raw/train.csv --output data/processed/ml_v1/f0_m2.json
```

E7 reuses the F0 M2 metrics, adds the E1 subset report on F0, and evaluates
E1, E4, E5, E6a and E6b on F1 and F2. Pool metrics by validation row count.
E8 takes the converged configuration with the lowest pooled E7 log loss.
It fits a single temperature on group-disjoint inner three-fold predictions
inside each outer development fold.

```powershell
$train = "data/raw/train.csv"
$reports = "data/processed/ml_v1"
foreach ($fold in 0,1,2) {
    python scripts/run_ml_development.py E7 --fold $fold --train-csv $train --output "$reports/f${fold}_e7.json"
    if ($LASTEXITCODE -ne 0) { throw "E7 failed on F$fold" }
}
python scripts/run_ml_confirmation.py E7 --reports-dir $reports
python scripts/run_ml_confirmation.py E8 --reports-dir $reports --train-csv $train
```

Run the synthetic smoke test with
`python -m pytest tests/test_ml_development.py`. Keep final holdout scoring
until after the full model and calibration decisions are frozen.

## Results

This section will be updated only with results produced by a merged `main`
commit.

The current test split contains only three rows, so a public leaderboard score
would be too noisy for model selection. All comparisons use the same
prompt-grouped, stratified five-fold OOF split.

| Model | OOF log loss | OOF accuracy | Candidate submitted | Commit |
| --- | ---: | ---: | --- | --- |
| Class priors | 1.097227 | 0.3491 | No | `5b9a5d9` |
| TF-IDF, raw | 1.126215 | 0.3794 | No | `5b9a5d9` |
| TF-IDF, calibrated | 1.088213 | 0.3826 | No | `5b9a5d9` |
| Pairwise features + LightGBM, raw | 1.024732 | 0.4768 | No | `5b9a5d9` |
| **Pairwise features + LightGBM, calibrated (exploratory)** | **1.024502** | **0.4768** | Local candidate | `5b9a5d9` |

The calibrated score is not an independent estimate of calibration gain. The
current reference model is the calibrated pairwise-feature LightGBM. Its
three-row candidate file is `submissions/lgbm_features_calibrated.csv` and passes
the local submission-schema check.

For a future group-disjoint outer evaluation, freeze the holdout fraction and
salt before viewing any results, then run:

```powershell
python scripts/evaluate_lgbm_calibration.py `
  --train-csv data/raw/train.csv `
  --split-salt "your-locked-salt" `
  --metrics-output reports/lgbm_nested_calibration_metrics.json
```

The command fits inner-fold LightGBM models and calibration only on outer
training rows, then scores raw and calibrated probabilities on outer validation
rows. It writes aggregate metrics only. A newly chosen split cannot make the
rows unseen to models already explored on the full training set.
