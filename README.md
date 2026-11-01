# FITE3010 Final Project: LMSYS Chatbot Arena

Human preference prediction for the LMSYS Chatbot Arena dataset. Given a user
prompt and two anonymous chatbot responses, the task is to estimate the
probabilities that response A wins, response B wins, or the comparison is a tie.
The primary competition metric is multi-class log loss.

> Status: Phase 0 repository setup. No competition results have been recorded
> yet.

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

## Results

This section will be updated only with results produced by a merged `main`
commit.

| Model | Validation log loss | Kaggle log loss | Commit |
| --- | ---: | ---: | --- |
| Pending |  |  |  |
