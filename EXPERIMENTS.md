# Experiment Log

This file is the compact index of meaningful experiments. Large outputs and
model weights belong in ignored artifact directories, not in Git.

## Rules

- Add an entry before interpreting a leaderboard score.
- Use the same fold manifest when comparing OOF log loss.
- Mark failed and abandoned experiments explicitly; they are part of the
  analysis deliverable.
- Link to a configuration or notebook when the parameter set is not obvious.

## Results

| ID | Date | Owner | Commit | Split | Model / features | OOF log loss | LB log loss | Runtime | Status |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| P-SYN-01 | 2026-11-02 | A | `abcf77f` | 5-fold grouped synthetic | Linear flat / exchange / S2BT | 0.8072 flat+exchange; 0.8140 S2BT | N/A | ~5 s | S2BT rejected as performance evidence |
| M0 | 2026-11-02 | A | `5b9a5d9` | grouped 5-fold | Class priors | 1.097227 | N/A | <1 s | Reference floor |
| M1a | 2026-11-02 | A | `5b9a5d9` | grouped 5-fold | Word TF-IDF + SGD | 1.126215 | N/A | 320 s | Rejected: overconfident |
| M1b | 2026-11-02 | A | `5b9a5d9` | grouped 5-fold | M1a + temperature/prior | 1.088213 | N/A | 11 s | Keep as lexical ablation |
| M1+ | 2026-11-02 | A | `5b9a5d9` | grouped 5-fold | 80 pairwise features + LightGBM | 1.024732 | N/A | 107 s | Current baseline |
| M1+c | 2026-11-02 | A | `5b9a5d9` | grouped 5-fold | M1+ + temperature/prior | **1.024502** | N/A | 11 s | **Current reference** |
| M2 |  |  |  |  | Transformer baseline |  |  |  | Planned |
| M3 |  |  |  |  | S2BT |  |  |  | Planned |
| M4 |  |  |  |  | Calibrated blend |  |  |  | Planned |

The historical M1+ and M1+c runs set `subsample=0.8` but left LightGBM's
`subsample_freq` at its default `0`, so row bagging did not occur. The baseline
code now states that effective behavior explicitly as `subsample=1.0` and
`subsample_freq=0`. Scores above are historical and have not been rerun after
this configuration clarification. Any bagged variant needs its own experiment
ID and OOF comparison.

## ML v1 development results

Use the locked [development configuration](configs/ml_v1.json) and compare the
LLM's first full F0 run with the uncalibrated E1 F0 reference. Input SHA-256:
`0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2`.
F0 has 30,483 fit and 15,439 validation rows.

| Experiment | Commit | Development split | Log loss | Decision |
| --- | --- | --- | ---: | --- |
| E1, 80 pair features and LightGBM | `9699bc6` | F0, RTX 4060 laptop CPU | 1.035162 | Exact reproduction of the controller reference |
| E1, 15 leaves | `9699bc6` | Same F0 and host | 1.032951 | +0.002212, below the 0.005 follow-up threshold |
| E1, 100 minimum leaf samples | `9699bc6` | Same F0 and host | 1.036045 | −0.000883 |
| E1, L2 = 5 | `9699bc6` | Same F0 and host | 1.034221 | +0.000941, below the 0.005 follow-up threshold |
| Eight length and empty-answer features with E1 parameters | `92bf709` | Same F0 and host | 1.071046 | E1 reproduced at 1.035162, improving log loss by 0.035884 |
| E2 with and without character 3–5 grams, C=0.1 | `68b6690` | Same F0 and host | 1.057445 words; 1.050356 words + characters | Both converged; character features improved F0 by 0.007089 |
| E2 character ablation confirmation, C=0.1 | `f67337a` | Three development folds, row weighted | 1.055152 words; 1.046775 words + characters | Improved all three folds by 0.008378 overall; weighted accuracy 44.70% to 45.54% |
| E7 E1 confirmation | `9699bc6` | Three development folds, row weighted | 1.028251 | Retain the original E1 configuration |
| E8 E1 with nested temperature scaling | `9699bc6` | Same three development folds | 1.028097 | Candidate; improvement was 0.000154 overall and varied by subset |

The target F0 sweep completed in 68.56 seconds on 2026-11-13. The confirmed
runner and aggregate receipt are indexed in the local dual-end handbook.
The length comparison completed in 56.07 seconds on the same host. Accuracy
was 43.27% with eight features and 46.78% with the full E1 feature set.
The character ablation completed in 416.26 seconds on 2026-11-14. Accuracy
rose from 44.31% to 45.20%, with 20 and 21 SAGA iterations respectively.

### F0 CPU performance on the target

The i9-13980HX reported 32 logical CPUs. E1 feature extraction took 39.30,
9.63, and 5.60 seconds with 1, 4, and 8 processes. All 80 columns matched
the serial matrix exactly. Median LightGBM fit and prediction time over two
runs per configuration was 6.99, 4.14, 2.70, and 2.09 seconds with 2, 4, 8,
and 16 threads. Every run reproduced E1 log loss 1.035162095949214 and
accuracy 46.78%. The signed `E1_F0_PARALLEL` rerun used 8 feature processes
and 16 LightGBM threads. Its target-side runtime was 16.28 seconds.

Reusing the training matrix from `TfidfVectorizer.fit_transform` reduced the
F0 character-ablation runtime from 416.26 to 288.60 seconds on the same target.
The word feature phase fell from 50.24 to 36.67 seconds and the additional
character phase from 306.07 to 193.85 seconds. Both candidates reproduced the
previous log losses, accuracies, and SAGA iteration counts exactly. This was
a single F0 performance rerun against the previous receipt.

### M4 frozen pure ML evaluation

`configs/ml_v1_m4.json` freezes uncalibrated E1 before the final evaluation.
E8 lowered three-fold weighted log loss by 0.000154 with identical accuracy
and a regression on F1. The final evaluation fits one model on the 45,922
development rows and evaluates it once on the 11,555 rows in the original
prompt-hash holdout. Prompt-group overlap is zero.

| Model | Final holdout log loss | Accuracy | Target elapsed seconds |
| --- | ---: | ---: | ---: |
| Frozen E1 | 1.026268 | 47.44% | 16.10 |

Target receipt `d40cefb894695e5ae196a33b7860cb2d` identifies the only final
holdout job for this freeze. Earlier exploratory work saw portions of these
rows. The Kaggle notebook uses the same model parameters and fits all labeled
rows for its separate, unlabeled test input.

Notebook receipt `c950f5a7e63b119eaa61c84d180bc21d` confirms offline execution
of all five code cells in 66.96 seconds, training on 57,477 rows. Output on
the three official public test rows matched the sample submission schema and
IDs. The maximum probability row-sum error was 2.22e-16.

## Arena 140k data ablations

Hold E1 features and model parameters fixed. The first comparison adds the
107,581-row audited 140k v1 extension to each original 55k training fold. The
second also restores audited first votes on shared development prompts with
different response pairs, plus independently recorded votes on the same
response pair. Remove restoration candidates sharing a validation prompt in
the respective fold. The 100k release is excluded from both experiments.

| Validation | Rows | 55k | Add 140k | Also preserve native repeats | Restored training rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| F0 | 15,439 | 1.035162 | 1.030752 | 1.030720 | 333 |
| F1 | 15,345 | 1.020966 | 1.020332 | 1.020308 | 336 |
| F2 | 15,138 | 1.028587 | 1.028618 | 1.028588 | 364 |
| Row-weighted | 45,922 | 1.028251 | 1.026567 | 1.026538 | — |

Expansion yielded a row-weighted log loss reduction of 0.001684 (paired 95%
prompt-group bootstrap interval −0.000134 to 0.003459). Restoring the two
types of omitted votes yielded a further reduction of 0.000029 (interval
−0.000319 to 0.000391). Accuracy was 47.15%, 47.67%, and 47.62%, respectively.
The restoration audit found 488 same-prompt, different-pair rows and 19
additional votes on repeated pairs. These effects describe the two restoration
types together. [Data preparation and commands](data/README.md#expansion-and-preservation-of-native-repeats).

For the time check, use the 19,431 v1 rows on or after 2025-07-11 UTC as the
fixed validation set. Starting with the 45,922 original development rows,
add 87,621 earlier 140k rows, then 428 eligible restoration rows. Purge 529
earlier v1 rows sharing validation prompts or sessions. Log loss was
1.104769, 1.037850, and 1.037739. Expansion improved by 0.066918 (paired 95%
interval 0.062055 to 0.071882), while restoration added 0.000111 (interval
−0.000519 to 0.000753). This measures performance on later 2025 Arena rows.
An independent Kaggle late submission tested the frozen E1 configuration on
all 57,477 original labelled rows and the 107,581-row v1 extension. The
offline Notebook used an attachment with the 80 E1 features and labels of
the public release subset. Kaggle single-submission and list lookups agreed:

| Submission | Training data | Public | Private |
| --- | --- | ---: | ---: |
| `58339239` | 55k | 1.02173 | 1.08758 |
| `58346705` | 55k + 140k v1 | 1.02310 | 1.07301 |
| Expanded minus baseline | | +0.00137 | −0.01457 |

[Kaggle Notebook](https://www.kaggle.com/code/hungrym/fite3010-lmsys-e1-55k-plus-140k-v1)

### Character TF-IDF/SVD on expanded E1

Add 32 SVD coordinates for each of Prompt, A, and B to the frozen E1
features. The 20,000-term character 3–5 gram vocabulary uses 4,096 rows
from the shared training subset. Fit IDF and SVD independently on the
training side of each split. The validation rows match the earlier expansion
experiment.

| Validation | Rows | E1 Log Loss | E1 + character SVD | Candidate minus E1 |
| --- | ---: | ---: | ---: | ---: |
| F0 | 15,439 | 1.030752 | 1.027491 | −0.003261 |
| F1 | 15,345 | 1.020332 | 1.015381 | −0.004950 |
| F2 | 15,138 | 1.028618 | 1.023655 | −0.004964 |
| Row-weighted | 45,922 | 1.026567 | 1.022180 | −0.004387 |
| Late 140k | 19,431 | 1.037850 | 1.031396 | −0.006455 |

On the i9-13980HX, serial and independent workers produced identical E1
features and sparse character counts in an initial 1,024-row check and
each timing run over the same 8,192 rows. Times are medians of two runs
after preparing the common input blocks. CPU use is worker CPU time divided
by elapsed time and by 32 logical CPUs. Memory is the maximum sum, across
repeats, of the individual worker peak working sets. It is an upper bound
for simultaneous worker residency and excludes the orchestration process.

| Workers | Seconds | Speedup | Mean CPU use | Sum of individual peaks |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 52.90 | 1.00× | 3.06% | 206 MiB |
| 4 | 20.28 | 2.61× | 11.67% | 736 MiB |
| 8 | 11.76 | 4.50× | 22.23% | 1,426 MiB |

The target run extracts E1 and character counts with eight independent
Python processes and reassembles the file shards in row order. F2 and late
140k scores exactly match the serial target run. Target elapsed time fell
from 1,117.98 to 464.67 seconds (2.41×), with the same four LightGBM threads.
The benchmark and full repeat used signed manifest revisions 15 and 16.
Worker affinity used the Windows default.

For the offline Kaggle comparison, refit IDF and SVD on all 165,058
labelled rows. Keep E1 and the character feature settings fixed. The
separate training preparation notebook verified both CSV hashes before
building the 176-column attachment. The scoring notebook pins the
attachment SHA-256 and uses the training projection for the hidden test.
See [notebook instructions](notebooks/README.md#expanded-e1-with-character-tf-idfsvd).

The CPU notebook ran with internet disabled. Its three visible sample rows
passed the ID, class-column order, and probability checks before the late
submission. Kaggle's submission detail and list returned the same scores:

| Submission | Features | Public Log Loss | Private Log Loss |
| --- | --- | ---: | ---: |
| `58346705` | Expanded E1 | 1.02310 | 1.07301 |
| `58351967` | Expanded E1 + character SVD | 1.01523 | 1.06813 |
| Character SVD minus expanded E1 | | −0.00787 | −0.00488 |

[Kaggle Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-lmsys-e1-55k-plus-140k-char-svd/versions/1)

### Official-vocabulary character SVD and Arena training weights

The target machine repeated the fixed official Prompt-grouped development folds
and the July 11, 2025 UTC time split. Character variants use a vocabulary fitted
on the same 4,096 official training rows per split, then fit IDF and 32 SVD
components per field on their own training data. In the all-row weight ablation,
these features are shared across models. Only the LightGBM training weights vary.

| External relative weight | Three-fold row-weighted Log Loss | Time-validation Log Loss (19,431 rows) |
|---:|---:|---:|
| 1 | 1.021946 | 1.032066 |
| 0.5 | 1.018913 | 1.034445 |
| 0.25 | 1.018285 | 1.037970 |

Weights of 0.5 improve the official development result by 0.003033 versus equal
weight (fold-stratified paired Prompt bootstrap 95% CI [−0.003793, −0.002221]).
The time score retains about 94% of the equal-weight expansion gain versus the
official-only character model (1.070754). The three-fold difference of 0.25
minus 0.5 is −0.000628 (95% CI [−0.001466, +0.000178]). The weighted freeze uses
0.5 to balance both validations.

On F0, two fixed-seed external subsets of 20,000 rows used the same total source
weight as the full 0.5 reference. The random subset scored 1.030765, the subset
stratified by response length, winner and prompt writing system scored 1.028368,
and the full model scored 1.024825. The two small subsets closed at F0. The
[weighted notebook freeze](configs/ml_v1_e1_char_weighted.json) records the
data digests and selection evidence for the resulting full-data candidate.

## Ablation matrix

The following rows record the controlled synthetic prototype; they are not
real-data results.

| Experiment | Exchange consistency | Two-stage head | Calibration | Blend | OOF log loss | Delta vs prior row |
| --- | --- | --- | --- | --- | ---: | ---: |
| Flat baseline | No | No | No | No | 0.808007 |  |
| Plus exchange | Yes | No | No | No | 0.807184 | -0.000823 |
| Plus two-stage | Yes | Yes | No | No | 0.813988 | +0.006804 vs exchange |
| Plus calibration |  |  |  |  |  |  |

## Failed attempts

| Date | Attempt | Observation | Decision |
| --- | --- | --- | --- |
| 2026-11-02 | S2BT v0 on controlled synthetic data | Exact exchange consistency, but +0.0068 grouped-OOF log loss versus a flat model with exchange augmentation | Keep S2BT as an ablation; promote only if real prompt-grouped OOF improves |
| 2026-11-02 | Raw TF-IDF baseline | OOF log loss 1.1262 was worse than the 1.0972 prior because SGD probabilities were overconfident | Keep as an ablation; always report calibration |
