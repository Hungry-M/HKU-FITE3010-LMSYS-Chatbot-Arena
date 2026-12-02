# Prompt Engineering for Arena Preference Prediction

The scored PE delivery is frozen Gemma 4 12B IT with zero-shot direct A/B/tie
readout and supervised probability calibration. Kaggle submission `58939834`
scored **1.01479 Public / 1.08421 Private**. The
[reproducibility index](pe_reproducibility.md) links the scored Notebook, exact
prompts, pinned model identifiers, training and evaluation sets, and the
teacher/student records for other project routes.

The earlier prompt-engineering research baseline is **Gemma 12B V1 with tie-only
calibration**. On 512 fresh F2 prompt groups, the change lowered weighted Log
Loss from **1.02507 to 1.00386** (paired difference **−0.02121**, 95% CI
**[−0.03025, −0.01235]**). The offline single-T4 run processed 0.066 questions
per second. The result serves as the standalone prompt-judging reference.

An earlier fixed blend of 50% expanded character-SVD LightGBM and 50% Gemma
12B short-reasoning V1 lowered Log Loss from 1.0150 to 0.9312 on 144 fresh F0
questions (paired 95% CI for the change [−0.1579, −0.0126]). The F1 blend
comparisons below had intervals that included zero.

## Evaluation setup

V1 asks what the user wanted, which answer delivered it, and how much evidence
there is for an A win, a B win, or a tie. Ties include equally useful answers,
equally unsuccessful answers, and cases with credible trade-offs. The judge
sees anonymous, complete conversation turns and uses frozen model weights.
E1 is an 80-feature LightGBM baseline. The expanded character-SVD model adds
character features and uses 138,064 F0-side training rows. Gemma E4B QLoRA (FT)
uses a trained classification head. Its predictions average the original and
swapped answer orders after restoring the A/B probability columns.

We use the [locked development split](../configs/ml_v1.json) (source CSV
SHA-256 `0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2`).
Each small evaluation cohort uses one row per normalized prompt group. Cohorts
below are distinct unless explicitly described as paired. The 11,555-row final
holdout remains sealed. Intervals are paired percentile bootstraps (10,000 draws,
seed `20261119` for the November 19 and 21 Gemma comparisons), stratified by length.

## How we arrived at Gemma 12B

- On 48 short F0 questions, the original GPT-6.1 Sol xhigh prompt (V0) scored
  0.9098, V1 scored 0.7834, and E1 scored 1.0444. On a new 144-question cohort,
  frozen V1 scored 0.9836 vs. 0.9886 for E1. The paired difference was −0.0051
  with 95% CI [−0.1363, +0.1280]. The exploratory equal blend scored 0.9107 on
  those same questions. This cloud judge was a development reference.
- A separate 4,096-question F0 screen used direct A/B/T token readout. Weighted
  Log Loss was 1.09042 for Qwen 9B Distill and 1.53648 for DeepSeek 8B, versus
  1.04170 for E1 and 0.93839 for swap-averaged E4B QLoRA. DeepSeek predicted a
  tie on 99.09% of rows with that configuration. Template, thinking-mode, and
  label-token controls were checked before drawing conclusions from the screen.
- On the 144 cloud-reference questions, Gemma 12B with full text and native
  reasoning scored 1.2468 with 60.4% accuracy. Qwen 9B Distill scored 2.3338
  and DeepSeek 8B scored 1.4630 using their native reasoning on full text.
  Shared truncation reduced Gemma's Log Loss to 1.0494, and direct A/B/T readout
  without reasoning scored 1.2910 on full text. E4B QLoRA scored 0.8833 on the
  same rows. Gemma 12B's accuracy justified testing faster, better-behaved
  probability output.

## Short-reasoning V1 and fixed blends

Gemma 12B Q4_0 uses the [frozen prompts and runtime settings](../configs/pe_gemma12b.json),
with 512 reasoning tokens and 896 total output tokens. Unusable outputs fall
back to uniform probabilities. Apply `0.97 × p + 0.01` to each PE probability
before blending. This preserves the probability sum and protects the true class
from a zero. The single RTX 3090 run took 11m 07s including loading and controls,
peaked at 10,038 MiB, and returned 141 valid vectors on the new cohort.

| Route | Log Loss | Accuracy | Paired change vs. corresponding baseline (95% CI) |
| --- | ---: | ---: | --- |
| E1 (ML) | 1.0190 | 47.9% | — |
| Expanded character SVD (ML) | 1.0150 | 52.1% | — |
| Gemma 12B short V1 (PE) | 1.2110 | 57.6% | +0.1960 vs. expanded ML [−0.0151, +0.4135] |
| 50% expanded ML + 50% short V1 PE | **0.9312** | **59.0%** | −0.0838 vs. expanded ML [−0.1579, −0.0126] |
| E4B QLoRA with answer swapping (FT) | 0.9185 | 54.9% | — |
| 75% E4B QLoRA + 25% short V1 PE | **0.8756** | **61.8%** | −0.0429 vs. E4B [−0.0826, −0.0055] |

| Length (48 per band) | Pure ML → 50/50 blend Log Loss | Change and paired 95% CI | Pure ML → blend accuracy |
| --- | ---: | --- | ---: |
| Short | 0.9943 → 0.8039 | −0.1904 [−0.2939, −0.0854] | 50.0% → 66.7% |
| Medium | 1.0219 → 0.9991 | −0.0227 [−0.1802, +0.1229] | 56.2% → 56.2% |
| Long | 1.0289 → 0.9905 | −0.0384 [−0.1531, +0.0788] | 50.0% → 54.2% |

Fitting the blend weight on these same 144 rows gave 46.33% PE and 0.9307 Log
Loss. The extra gain was about 0.0005. Carry the prespecified 50/50 ML+PE and
75/25 FT+PE blends into F1. Fit any future calibration or weighting on separate
development groups before assessing it on new groups.

## November 21 Farm comparison

After all four configurations passed 32/32 technical checks, a 288-question F0
screen compared the existing short reasoning judge, written probabilities after
a shared reasoning trace, and A/B/T token scores after that same trace. The token
scores are normalized across the three labels and then receive the same 1% floor.
The run completed in 53m 32s for the 288-question stage on one RTX 3090. All
288 token-readout rows and 280/288 incumbent rows were valid. The eight invalid
incumbent outputs were scored with the prespecified uniform fallback.

| Route on the same 288 rows | Log Loss | Accuracy |
| --- | ---: | ---: |
| Gemma 12B short V1 (incumbent) | 1.3466 | 51.7% |
| Gemma 12B shared reasoning, then written probabilities | 1.5433 | 51.0% |
| Gemma 12B shared reasoning, then A/B/T token scores | 1.2740 | 53.5% |
| E1 (ML) | 1.0121 | 46.5% |
| Expanded character SVD (ML) | 0.9982 | 51.7% |
| E4B QLoRA with answer swapping (FT) | 0.9638 | 52.4% |

Token readout improves on writing probabilities from the same trace by −0.2693
[−0.4748, −0.0710]. Its difference from the incumbent is −0.0726
[−0.2540, +0.1047]; its loss remains higher than expanded ML by +0.2757
[+0.1225, +0.4333]. The 24 longest questions favor the incumbent in the point
estimate, so keep the incumbent as the locked blend reference for F1.

| Length | n | Readout Log Loss / accuracy | Expanded ML Log Loss / accuracy | Paired change (95% CI) |
| --- | ---: | ---: | ---: | --- |
| Short | 88 | 1.2370 / 59.1% | 1.0384 / 47.7% | +0.1986 [−0.1105, +0.5158] |
| Medium | 88 | 1.1230 / 55.7% | 0.9372 / 59.1% | +0.1858 [−0.0616, +0.4474] |
| Long | 88 | 1.4327 / 47.7% | 1.0163 / 50.0% | +0.4165 [+0.1486, +0.6934] |
| Tail | 24 | 1.3809 / 45.8% | 1.0089 / 45.8% | +0.3720 [−0.0491, +0.8321] |

On the locked 96-row layout subset, token readout with complete turn text scored
1.2685 versus 1.4435 with JSON text (−0.1751 [−0.3427, −0.0224]). Token counts
audited across all 288 inputs fell from 389,088 to 379,692 (2.41%). That is a
reduction in input tokens. Kaggle end-to-end throughput still needs measurement.
See the [aggregate metrics](prompt_engineering_metrics.json) for full precision.

## Calibration on separate development questions

We fitted two probability corrections using only valid short V1 predictions from
the earlier 144 F0 questions (141 usable rows). The later 288 questions share no
normalized prompt groups with the fitting batch. One method fits a temperature
and a tie offset. The [empirical calibration](../src/arena/pe_calibration.py)
method uses bins of predicted tie probability and bins of winner confidence
conditional on a non-tie. It uses observed vote frequencies with 20 prior
counts per bin so sparse bins shrink toward the calibration-set base rate.
Invalid judge outputs keep the original uniform fallback. The base model,
prompt, and inference budget stay fixed.

| Same-question comparison | 288 later F0 groups | F1 primary 144 groups |
| --- | ---: | ---: |
| Short reasoning V1 with 1% floor | 1.3466 | 1.3901 |
| Short V1 + frozen temperature and tie offset | **1.0190** | **1.0127** |
| Short V1 + frozen empirical bins | 1.0529 | 1.0199 |

On F1, the paired Log Loss changes from uncalibrated short V1 were −0.3774
[−0.5489, −0.2132] for temperature and tie, and −0.3702 [−0.5773, −0.1793]
for empirical bins. The difference between the two calibrators was +0.0072
[−0.0536, +0.0692] for empirical bins minus temperature and tie. The F1 primary
comparison has 48 new prompt groups per length band and 24 additional tail rows
reported separately. The earlier F0 fit is frozen for both evaluation cohorts.

On the 288 later F0 groups, the existing uncalibrated 50% ML + 50% PE blend
scored 0.9771 versus 0.9982 for ML. The paired change was −0.0211 [−0.0735,
+0.0315]. The uncalibrated 75% FT + 25% PE blend scored 0.9420 versus 0.9638
for FT, a change of −0.0218 [−0.0488, +0.0037]. Both intervals cross zero.
We keep the same weights for F1 and evaluate standalone calibration separately.

### Fixed ML + PE on F1

On the 144 primary F1 questions, 50% expanded character-SVD ML + 50% short
V1 PE scored **0.9844** with **53.5%** accuracy. Expanded ML alone scored
**1.0167** with **48.6%** accuracy. The paired difference was −0.0323
[−0.1059, +0.0413]. The long-band estimate favored ML. The tail stayed separate
from the primary comparison because that band was oversampled.

| F1 length band | Rows | Character ML Log Loss / accuracy | Fixed ML+PE Log Loss / accuracy | Paired change (95% CI) |
| --- | ---: | ---: | ---: | --- |
| Short | 48 | 1.0365 / 41.7% | 0.9589 / 58.3% | −0.0776 [−0.2232, +0.0675] |
| Medium | 48 | 0.9935 / 52.1% | 0.9419 / 58.3% | −0.0515 [−0.1645, +0.0672] |
| Long | 48 | 1.0202 / 52.1% | 1.0523 / 43.8% | +0.0321 [−0.0822, +0.1473] |
| Tail | 24 | 1.0274 / 45.8% | 0.9017 / 75.0% | −0.1257 [−0.3096, +0.0608] |

The rebuilt expanded ML baseline used 138,158 F1-side rows and reproduced the
archived whole-F1 score to within 0.00011 (1.0157555 locally, 1.0156508 in the
archived run).

### Fixed FT + PE on F1

The previously frozen 75% E4B QLoRA + 25% short V1 PE blend scored **0.8916**
versus **0.8983** for E4B alone on the 144 primary F1 questions. The paired
change was −0.0066 [−0.0419, +0.0268]. Accuracy was 54.9% for the blend and 56.9%
for E4B alone. The comparison uses the archived 1,024-token, seed-42 F1 adapter
and averages original and swapped predictions after aligning A and B.

| F1 length band | E4B QLoRA Log Loss / accuracy | Fixed FT+PE Log Loss / accuracy | Paired change (95% CI) |
| --- | ---: | ---: | --- |
| Short | 0.8685 / 62.5% | 0.8526 / 58.3% | −0.0160 [−0.0817, +0.0459] |
| Medium | 0.8340 / 60.4% | 0.8312 / 58.3% | −0.0029 [−0.0614, +0.0515] |
| Long | 0.9922 / 47.9% | 0.9912 / 47.9% | −0.0011 [−0.0584, +0.0533] |
| Tail | 0.9976 / 54.2% | 0.8998 / 54.2% | −0.0979 [−0.2117, +0.0068] |

Both fixed blends improved the primary F1 point estimate, with intervals that
include zero. The separately reported tail result is based on 24 rows.

To apply the [frozen calibrators](../configs/pe_calibration_f0.json), floor valid
raw short V1 probabilities with `0.97 * p + 0.01`. Pass the floored matrix and
the saved `histogram` object to `apply_histogram`, or apply a softmax to
`inverse_temperature * log(p) + [0, 0, tie_logit_offset]`. Emit a uniform row
for an invalid prediction. No extra model call is needed for either correction.

## Independent F1 confirmation of the prompt and calibration

At the F1 stage, we retained **Gemma 12B short-reasoning V1 with the original
frozen F0 calibrator** after evaluating 512 fresh prompt groups. We ran V1 and a
paraphrase of its output instructions with seeds 42 and 43. Both prompts used
the original calibrator. A second comparison reused the two V1 runs to test a
calibrator that adjusts tie probability and conditional A/B odds separately.
Its three parameters came from 141 valid F0 predictions. We averaged the two
seed losses per question, used a paired bootstrap within length bands, and
weighted the overall estimate by the eligible F1 length distribution.

| F1 length band | Groups | V1 | Paraphrase | V1 with separate calibration | Frozen character ML | Paraphrase minus V1 (95% CI) | Separate minus original calibration (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall (weighted) | 512 | 1.02339 | 1.03924 | 1.02013 | 0.99584 | +0.01585 [−0.02492, +0.05634] | −0.00326 [−0.02130, +0.01577] |
| Short | 128 | 0.93039 | 0.95425 | 0.94113 | 1.01936 | +0.02387 [−0.04909, +0.09480] | +0.01074 [−0.01516, +0.04070] |
| Medium | 128 | 1.07393 | 1.08453 | 1.06399 | 0.97062 | +0.01060 [−0.05131, +0.07319] | −0.00993 [−0.03940, +0.02080] |
| Long | 144 | 1.02830 | 1.04681 | 1.02264 | 1.03128 | +0.01852 [−0.03413, +0.07230] | −0.00565 [−0.03068, +0.02015] |
| Tail | 112 | 1.12600 | 1.13124 | 1.08400 | 1.04304 | +0.00524 [−0.05773, +0.06952] | −0.04200 [−0.06598, −0.01769] |

Weighted accuracy was 51.55% for V1, 52.29% for the paraphrase, 51.66% for
V1 with separate calibration, and 51.57% for character ML. All 12 semantic
controls passed. V1 had 1,009 valid predictions out of 1,024 and the
paraphrase had 1,019. The remaining predictions used the uniform fallback.
Both comparisons required an overall 95% interval below zero to adopt the
change.

The exploratory tail gain for the paraphrase did not replicate. Separate
calibration reduced the weighted tie-versus-winner loss by 0.01469 and
increased the weighted conditional A/B loss by 0.01143. Its tail result is
a subgroup finding. The tail accounted for 0.97% of the weighted population.

## Independent F2 confirmation of tie-only calibration

The standalone PE baseline is **Gemma 12B V1 with tie-only calibration**. A
private offline Kaggle Notebook ran one V1 inference per prompt group on 512
fresh F2 groups with seed 42. Both calibrators used the same predictions. The
candidate recalibrates the tie probability with frozen F0 coefficients and
keeps the original conditional A/B probabilities. We weighted the overall
scores by the eligible F2 length distribution and used a paired bootstrap
within the four length bands.

| F2 length band | Groups | Original Log Loss | Tie-only Log Loss | Paired change (95% CI) | Valid predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall (weighted) | 512 | 1.02507 | 1.00386 | −0.02121 [−0.03025, −0.01235] | 503/512 |
| Short | 128 | 0.98532 | 0.96344 | −0.02188 [−0.03989, −0.00531] | 125/128 |
| Medium | 192 | 1.03968 | 1.01765 | −0.02203 [−0.03507, −0.00996] | 190/192 |
| Long | 128 | 1.04998 | 1.02998 | −0.02000 [−0.03894, −0.00294] | 124/128 |
| Tail | 64 | 1.01979 | 1.01978 | −0.00001 [−0.02307, +0.01969] | 64/64 |

Both calibrators scored 53.19% weighted accuracy. All three semantic controls
passed. Nine predictions used the uniform fallback. The offline run took
2 hours 9 minutes on one T4. The overall interval met the adoption criterion.

Pass the raw A/B/tie matrix, a Boolean format-validity mask, and the frozen
configuration to `apply_tie_only`. It applies the probability floor and
returns three normalized probabilities per row. [Calibration function](../src/arena/pe_calibration.py)
· [Frozen configuration](../configs/pe_calibration_f0.json)

### Reproduce the F2 score from saved predictions

With the repository dependencies installed, put the local F2 scoring input
at `artifacts/pe/f2-scoring-input.json` and run this command from the repository
root. The scorer reads the two calibrators from the checked-in configuration.

```text
python scripts/score_pe_tie_f2.py artifacts/pe/f2-scoring-input.json
```

The input SHA-256 is
`ae5d1a4a04ffeef6af60eebafd3cb3f48891a6eea2dd970fdb81297f52ebf1a4`.
It contains the 512 anonymous case aliases in the frozen scoring order,
length bands, development labels, validity flags, and raw V1 probabilities.
The scorer prints weighted and per-band Log Loss, paired 95% intervals,
accuracy, and valid counts. The paired bootstrap uses 10,000 draws and seed
`20261119`. Scoring runs locally on CPU.

## Dual-T4 direct scoring on the same F2 cohort

A private offline run used one Gemma 12B replica per T4 to score the A/B/tie
labels directly from the full dialogue. It ran once on each of the same 512
F2 prompt groups. We fit its original calibrator on 144 early F0 predictions
and compared the frozen output with the saved V1 tie-only baseline.

| F2 length band | Groups | V1 Log Loss | Direct Log Loss | Direct minus V1 (95% paired CI) |
| --- | ---: | ---: | ---: | ---: |
| Overall (weighted) | 512 | 1.00386 | 1.02407 | +0.02021 [−0.03116, +0.07250] |
| Short | 128 | 0.96344 | 1.01593 | +0.05249 [−0.05075, +0.15158] |
| Medium | 192 | 1.01765 | 1.03320 | +0.01555 [−0.05866, +0.08868] |
| Long | 128 | 1.02998 | 1.01622 | −0.01376 [−0.10980, +0.08182] |
| Tail | 64 | 1.01978 | 0.97133 | −0.04845 [−0.16805, +0.07025] |

The run took 14 minutes 22 seconds. All six controls passed and 511 of 512
predictions were valid. One tail request timed out and used the uniform
fallback. Length-weighted throughput was 1.103 questions per second. The
observed durations project to 6.35 hours for 25,000 questions, including
fixed overhead. Weighted accuracy was 53.19% for V1 and 50.75% for direct
scoring.

The standalone F2 reference is V1 with tie-only calibration. In a post-hoc
replay, applying a separate F0-fitted tie correction to the direct scores
gave 1.00960 Log Loss. The paired change from V1 was +0.00574
[−0.04321, +0.05521]. This candidate requires a separate development check
before adoption.

We tested the fast candidate in Kaggle Late Submission `58939834`. The
offline dual-T4 Notebook used direct scoring with the separate F0-fitted
tie correction and scored **1.01479 public / 1.08421 private**. We verified
the completed submission on November 27 (UTC+8). [Submission Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-gemma-12b-direct-pe-late-submission/versions/1)

## Recompute the fixed blend

With repository dependencies installed, run the scorer on a local, already
joined CSV, one row per distinct prompt group. Use the same original answer
order for each model and the label. Use the original cohort order if matching
historical bootstrap endpoints exactly. Keep the CSV in an ignored local
directory. The scorer expects upstream failures to have been replaced with
uniform probabilities and applies the 1% floor itself.

```text
id,band,label,ml_a,ml_b,ml_tie,pe_a,pe_b,pe_tie,ft_a,ft_b,ft_tie
```

`label` is `0`, `1`, or `2` for A, B, or tie. Bands use `short`, `medium`,
`long`, and `tail` with boundaries at 1,500, 4,500, and 12,000 total dialogue
characters. The published short reasoning blend uses the first three bands.
The original row-level inputs and predictions remain in the local experiment
workspace. The shared script also accepts newly generated paired predictions.

```powershell
python scripts/score_pe_blend.py artifacts/pe/f0_aligned.csv
python -m pytest tests/test_pe_reproduction.py
```

For an offline Notebook, use [`arena.pe_input`](../src/arena/pe_input.py) to read
the mounted `test.csv`, parse its JSON arrays, and build the user message from
full dialogue text and turn markers. The iterator returns the ID separately so
the Notebook can write the three output probabilities in the correct order.

## Qwen 27B candidate

Try Qwen3.8-27B `Q4_K_M` GGUF with `llama.cpp` split by layers across the two
Kaggle T4s. Start with A/B/tie controls and 24–32 offline cases including long
inputs. Compare whole-machine throughput to Gemma 12B using one replica per GPU
if memory allows. A 25,000-row job needs at least 0.87 questions per second to
meet the internal eight-hour budget including startup and file output. If the
offline smoke passes, lock a same-question F0 comparison and use an independent
F1 cohort for confirmation. The vLLM INT4 deployment is a follow-up option.
