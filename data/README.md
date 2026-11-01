# Data

The competition data is not redistributed in this repository.

## Source

Accept the rules and download the data from:

<https://www.kaggle.com/competitions/lmsys-chatbot-arena/data>

Create a Kaggle access token and place it at `~/.kaggle/access_token`, then run:

```powershell
python scripts/download_data.py
```

The token can instead be supplied through `KAGGLE_API_TOKEN`. The download
script never writes credentials into the repository.

## Expected local layout

```text
data/
├── raw/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── processed/
│   ├── fold_manifest.csv
│   └── ...
└── manifest.sha256
```

All files except this README are ignored by Git.

## Current source snapshot

| File | Rows | SHA-256 |
| --- | ---: | --- |
| `train.csv` | 57,477 | `0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2` |
| `test.csv` | 3 | `4d6a47208951532a0b6bf862a75531806270f4782afc342125fd399682d09957` |
| `sample_submission.csv` | 3 | `e57b163939f13472cb79f019436a3d980fa1fd6fc69db6177d9fcf8c7b55d4e9` |

The three-row test split makes the public leaderboard too noisy to guide model
selection. Use the prompt-grouped OOF protocol for all decisions.

## First audit

After download, record and verify:

- file names, sizes, and SHA-256 checksums;
- train/test row counts and columns;
- missing values and duplicate IDs;
- class balance;
- duplicate and near-duplicate prompt counts;
- prompt-grouped cross-validation feasibility;
- the exact sample-submission column order and row count.

Store generated split manifests under `data/processed/` and reference their
version in `EXPERIMENTS.md`.
