# Data

The competition data is not redistributed in this repository.

## Source

Accept the rules and download the data from:

<https://www.kaggle.com/competitions/lmsys-chatbot-arena/data>

## Expected local layout

```text
data/
├── raw/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── processed/
│   ├── fold_manifest.parquet
│   └── ...
└── manifest.sha256
```

All files except this README are ignored by Git.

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
