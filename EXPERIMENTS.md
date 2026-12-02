# Experiment Log

This file is the compact index of meaningful experiments. Large outputs and
model weights belong in ignored artifact directories, not in Git.

## Prompt-judging study

The scored PE configuration and its exact prompts are indexed in
[PE reproducibility](reports/pe_reproducibility.md). Submission `58939834` is
the zero-shot Gemma 12B direct-readout Notebook with supervised calibration
and scored 1.01479 Public / 1.08421 Private. The index also records the
separate Qwen R, Bonsai and distillation training runs.

The [prompt engineering report](reports/prompt_engineering.md) covers GPT V0/V1,
the offline Gemma 12B, Qwen 9B, and DeepSeek 8B runs, and the fixed ML+PE and
FT+PE blends. It includes the November 21 readout comparison, aggregate metrics,
runtime configuration, and a scorer for aligned development predictions.

On 2026-11-25 the PE route confirmed tie-only calibration on 512 grouped F2
development questions sampled from the locked LMSYS split (source SHA-256
`0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2`). The
private offline Kaggle Notebook used Gemma 12B V1 and seed 42. One T4 took
2:09:23. On identical predictions the frozen original and tie-only calibrators
scored 1.02507 and 1.00386 weighted development Log Loss. The paired difference
was −0.02121 [−0.03025, −0.01235]. The latter is the earlier research baseline.
See the [F2 report and reproduction command](reports/prompt_engineering.md#independent-f2-confirmation-of-tie-only-calibration).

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
