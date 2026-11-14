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

The three-row `test.csv` is the public input sample. Kaggle supplies the scoring
input when it executes a submission. Use prompt-grouped development folds for
model selection.

## Additional Arena releases

The local workspace stores the grouped public mirror in
`fite3010-lmsys-training-data/` alongside `lmsys-chatbot-arena-dataset/`.
The mirror's 55k CSV matches the existing Kaggle training CSV byte for byte.
Keep the 100k and 140k Parquet files in their original release directories and
write converted inputs to `prepared/arena140k-v1/`. The M4 baseline Notebook
uses the original 55k input. The separate expansion Notebook uses the same
model configuration and adds the audited 140k v1 extension.

Install PyArrow in the audit environment, then run from the repository root:

```powershell
$arena = 'D:/Desktop/FITE3010/fite3010-lmsys-training-data'
$kaggle = 'D:/Desktop/FITE3010/lmsys-chatbot-arena-dataset'
$prepared = Join-Path $arena 'prepared/arena140k-v1'
New-Item -ItemType Directory -Force $prepared | Out-Null
python scripts/prepare_arena_releases.py --kaggle-dir $kaggle --arena-dir $arena `
  --output "$prepared/audit.json" --prepared-140k "$prepared/train-extension.csv"
python scripts/compare_arena140k_f0.py --train-csv "$kaggle/train.csv" `
  --extension-csv "$prepared/train-extension.csv" --audit "$prepared/audit.json" `
  --output "$prepared/e1-f0-comparison.json"
```

The audit checks hashes and counts prompt and pair intersections. It maps
`tie` and `both_bad` variants to the competition tie class. The 140k extension
uses the first comparable vote in each session (`evaluation_order == 1`),
excludes normalized prompts shared with Kaggle train or the visible sample,
deduplicates pairs across orientations and excludes conflicting labels for a
repeated pair. The comparison adds the extension to the training side of F0
and scores both configurations on the same original F0 validation rows.

Keep 100k for separately reported research. Its June–August 2024 collection
includes dates in the Kaggle final private test collection window. Public
release alone cannot establish that its labels are independent of that test.
The 140k experiment also uses a later model and prompt distribution, so its
local result alone does not establish Kaggle submission eligibility or score.

The audited mirror contained 106,134 and 135,634 rows respectively. The 100k
timestamp count for July 30 through August 5 UTC inclusive was 11,168 rows.
The v1 conversion retained 107,581 rows from 140k. On the original 15,439 F0
validation rows, adding them moved E1 log loss from 1.035162 to 1.030752 and
accuracy from 46.78% to 47.53%. This was a single exploratory run, below the
planned 0.005 improvement for prioritizing three-fold confirmation.

### Expansion and preservation of native repeats

Keep the original v1 extension intact for the expansion comparison. Generate a
separate additions file containing only votes omitted by v1:

```powershell
python scripts/prepare_arena_native_repeats.py --kaggle-dir $kaggle --arena-dir $arena `
  --strict-csv "$prepared/train-extension.csv" --strict-audit "$prepared/audit.json" `
  --output "$prepared/train-extension-native-additions.csv" `
  --audit "$prepared/native-additions-audit.json"
python scripts/compare_arena140k_f0.py --train-csv "$kaggle/train.csv" `
  --extension-csv "$prepared/train-extension.csv" --audit "$prepared/audit.json" `
  --native-csv "$prepared/train-extension-native-additions.csv" `
  --native-audit "$prepared/native-additions-audit.json" `
  --fold 1 --fold 2 --fold 0 --feature-workers 4 --model-threads 4 `
  --output "$prepared/e1-three-fold-augmentation.json"
```

The additions keep first votes with a different response pair on a shared
development prompt, and repeat votes on an identical pair within 140k when
vote IDs, first-vote sessions, and timestamps distinguish them. Disagreement
is allowed for these votes. Identical pairs shared with 55k, ambiguous records,
and all shared prompts with the locked holdout or visible sample are excluded.
The 100k release contributes no training or validation rows.
In each fold, remove any addition that shares a prompt with that fold's
validation rows. The fold assignment, validation rows, and 80-feature E1
parameters are fixed. Report the expansion effect against 55k alone and the
native-additions effect against the v1 expansion, along with paired percentile
intervals based on resampling validation prompt groups. The intervals reflect
variation across validation groups for the fitted models.

Use the same three variants for a time-based check, with original 55k
development rows as the baseline and strictly earlier 140k rows on the
training side. Join timestamps and sessions from the pinned raw shards. The
late validation rows are the conservative 140k rows on or after the UTC cutoff.
Purge earlier training rows that share a validation prompt or session.

```powershell
python scripts/compare_arena140k_time.py --train-csv "$kaggle/train.csv" `
  --arena-dir $arena --prepared $prepared --cutoff-utc '2025-07-11T00:00:00' `
  --output "$prepared/e1-time-augmentation.json"
```

### Offline Kaggle comparison

Build a separate Notebook and numeric attachment from the audited v1 CSV:

```powershell
python scripts/build_arena140k_kaggle_candidate.py --prepared $prepared `
  --output '<new staging directory>' --owner '<Kaggle username>'
```

The attachment stores the 80 E1 features and labels of the cleaned 107,581-row
public Arena release subset. It contains no original conversation text or row
IDs. The Notebook checks its digest and column order, generates the same E1
features from the official competition inputs, and fits on 165,058 rows. Attach
the competition input and the numeric dataset, disable networking, and run on
CPU. For a local check set `LMSYS_INPUT_DIR`, `LMSYS_140K_FEATURES`, and
`LMSYS_WORKING_DIR` to the corresponding local paths.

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
