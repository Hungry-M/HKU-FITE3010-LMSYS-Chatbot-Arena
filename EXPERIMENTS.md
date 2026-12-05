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

## Selective review on F0

Quan Heng ran these experiments with Arena Qwen 9B, a 1,536-token cap, seed 42,
and the locked grouped F0 split (30,483 fit and 15,439 validation rows). The
[reproduction guide](reports/agent_selective_review.md) records the data checksum,
frozen configuration, code and model assets. The
[Agent F0 Release](https://github.com/Hungry-M/HKU-FITE3010-LMSYS-Chatbot-Arena/releases/tag/agent-f0-repro-v1)
pins the delivery commit and carries the source hashes, sample IDs and
predictions for the historical runs. These runs were scored on F0.

| Run | Date and hardware | Matched F0 log loss | Decision |
| --- | --- | --- | --- |
| Short-rubric screen and confirmation | 2026-11-25 to 2026-11-27, two T4s | 192-group screen 0.809394 → 0.806857, then 512-group confirmation 0.849625 → 0.846812 | Keep the original first-pass prompt because the confirmation interval crossed zero. |
| Order-disagreement reread | 2026-11-27, two T4s | 0.897220 → 0.896577, 1,024 groups (187 reviews) | Enable generic reread in the Agent profile. |
| Topic prompts and evidence review | 2026-12-01, RTX 4060 Laptop GPU | 0.907357 → 0.905708 on 1,024 general items and 0.814855 → 0.812470 on 55 tool-eligible items | Keep as a diagnostic experiment. General-sample forward time rose 20.4% and the paired interval crossed zero. |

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

### Answer-order averaging for weighted character SVD

Signed jobs R30–R33 fit one frozen weighted E1 model per split. The same model
predicts both answer orders. The swapped result is mapped back to the original
class order and averaged with the original result. The original-order scores
reproduced the earlier 0.5 references within `1e-6`. Validation reuses fitted
character projections and remaps the 80 E1 numeric features. The small-sample
remapping check exactly matched direct extraction from swapped text.

| Validation | Rows | Original Log Loss | Swap average | Difference |
|---|---:|---:|---:|---:|
| F0 | 15,439 | 1.024825 | 1.022914 | −0.001911 |
| F1 | 15,345 | 1.011540 | 1.010286 | −0.001254 |
| F2 | 15,138 | 1.020357 | 1.018314 | −0.002043 |
| Three folds, row weighted | 45,922 | 1.018913 | 1.017178 | −0.001735 |
| 2025 time validation | 19,431 | 1.034445 | 1.033425 | −0.001020 |

The Prompt-group paired 95% interval is [−0.002318, −0.001142] for the
three-fold row-weighted result and [−0.001823, −0.000208] on time validation.
Three-fold changes by subset are +0.005042 for A wins, −0.009237 for B wins,
−0.001086 for ties and +0.000537 for long answers. All four runs completed in
about 53 minutes on the target.

Signed job R34 ran the [swap-average notebook](notebooks/submit_e1_arena140k_char_svd_weighted_swap.ipynb)
offline on all 165,058 training rows using the [inference freeze](configs/ml_v1_e1_char_weighted_swap.json).
The notebook produced the expected submission schema on all three official
public sample rows in 375.8 seconds. The maximum probability difference under
answer exchange, after reversing the winner columns, was `5.56e-17`. The earlier
weighted and scored notebooks reproduced their existing generated content.

### Fixed-data F0 model comparisons

The full weighted training pool, E1 parameters, character SVD and two-order
inference are shared. Each candidate changes one training or feature choice.
The F0 control has 15,439 validation rows and reproduces R30 at 1.022914.

| Signed run | Candidate | Log Loss | Difference | Prompt-group paired 95% interval |
|---|---|---:|---:|---:|
| R35 | Train on both answer orders | 1.020989 | −0.001926 | [−0.003276, −0.000681] |
| R36 | Last-turn prompt and answer matching | 1.022322 | −0.000592 | [−0.001386, +0.000142] |
| R37 | Tie and conditional winner heads | 1.023208 | +0.000294 | [−0.000839, +0.001513] |

R35 represents 138,064 training battles in 276,128 orientations. The two
orientations each receive half the original battle weight. Log Loss also fell
in A wins (−0.002188), B wins (−0.002335), ties (−0.001172) and long answers
(−0.002418). The result qualified the candidate for F1, F2 and time validation.

R36 adds three train-fitted word TF-IDF cosine features. The final prompt and
answers are aligned by turn position. There were 1,971 usable multi-turn
validation rows. The long-answer difference was −0.000041, and the overall
paired interval crossed zero. Further splits were reserved for swap training.

R37 fits the tie head on all 138,064 training rows and the winner head on the
99,505 decisive rows. The A-win and B-win subsets improved, while Log Loss rose
by 0.002908 on true ties and 0.001044 on long answers. R37 closed at F0.

### Answer-order training across development folds and time validation

R38–R40 rerun the same ablation against the matching answer-order averaging
control. Each control reproduces its earlier score within `1e-6`.

| Validation | Rows | Inference-only control | Both-order training | Difference | Prompt-group paired 95% interval |
|---|---:|---:|---:|---:|---|
| F0 | 15,439 | 1.022914 | 1.020989 | −0.001926 | [−0.003276, −0.000681] |
| F1 | 15,345 | 1.010286 | 1.008559 | −0.001727 | [−0.002815, −0.000653] |
| F2 | 15,138 | 1.018314 | 1.017870 | −0.000444 | [−0.001599, +0.000646] |
| Three folds, row weighted | 45,922 | 1.017178 | 1.015807 | −0.001371 | [−0.002053, −0.000751] |
| 2025 time validation | 19,431 | 1.033425 | 1.032468 | −0.000957 | [−0.001671, −0.000199] |

Long-answer Log Loss fell by 0.000961 over the three folds and by 0.000952 on
time validation. True-tie loss rose by 0.000201 and 0.001459 respectively. The
candidate's mean tie probability on long answers was 28.88% versus a 27.73%
observed rate in development, and 25.57% versus 26.73% in time validation.
The [training and inference freeze](configs/ml_v1_e1_char_weighted_augmented.json)
retains the uncalibrated probabilities.

Signed job R41 ran the [augmented notebook](notebooks/submit_e1_arena140k_char_svd_weighted_augmented.ipynb)
offline in 901.9 seconds. All 165,058 battles produced 330,116 orientations
with the original weight sum preserved. The official public sample passed
submission validation, and the maximum order-exchange error was `5.6e-17`.

### Compute 2.0 Arena 100k expansion

The 165k swap-augmented model reproduced its F0 Log Loss of 1.020988715505315
at both 24 and 32 LightGBM threads. The two fits took 14.1 and 16.6 seconds on
shared features. The expansion runs used 24 LightGBM threads and eight
single-threaded character workers.

| Training change | Validation | Rows | Control Log Loss | Candidate Log Loss | Difference | Prompt-group paired 95% interval |
|---|---|---:|---:|---:|---:|---|
| Add out-of-window votes to 165k | F0 | 15,439 | 1.020989 | 1.021370 | +0.000381 | [−0.001489, +0.002160] |
| Add out-of-window votes to 165k | 2025 time | 19,431 | 1.032468 | 1.033269 | +0.000801 | [−0.000744, +0.002281] |
| Add window votes to the outside snapshot | F0 | 15,439 | 1.021370 | 1.022010 | +0.000640 | [−0.000172, +0.001445] |
| Add window votes to the outside snapshot | 2025 time | 19,431 | 1.033269 | 1.033684 | +0.000415 | [−0.000259, +0.001113] |

Each split keeps its original validation rows. The added training rows are
prompt-group filtered against validation and the locked holdout. The time split
also keeps its original training cutoff. Each fit learns IDF and SVD on its
training rows while using the same official-training vocabulary. The window
comparison appends selected votes to the outside training order.

The outside expansion lowers true-tie Log Loss by 0.058171 on F0 and by
0.042955 on time validation, while both winner subsets deteriorate. The
window-only increment lowers true-tie Log Loss by 0.001696 and 0.002042,
respectively. With the frozen per-row weight of 0.5, 165k remains the default
pure-ML candidate. The smallest observed system memory headroom was 76 MiB
during the expanded SVD. The [Compute 2.0 bundle builder](lan_runner/build_e1_compute2_bundle.py)
and [runner](lan_runner/run_e1_compute2.py) reproduce the paired protocol.

### Downweighting the out-of-window Arena 100k source

The two 260k fits use the same training rows, projections and labels.
The official and clean 140k sources keep relative weights 1 and 0.5.
Only the outside 100k source changes from 0.5 to 0.25 before per-fit
normalization. Both historical controls reproduced exactly.

| Validation | 165k | 260k at 0.5 | 260k at 0.25 | Difference vs 0.5 | Prompt-group paired 95% interval |
|---|---:|---:|---:|---:|---|
| F0 | 1.020989 | 1.021370 | 1.020888 | −0.000481 | [−0.001237, +0.000319] |
| 2025 time | 1.032468 | 1.033269 | 1.032597 | −0.000672 | [−0.001203, −0.000106] |

The paired changes against 165k are −0.000100 on F0 and +0.000129 on time
validation. Both intervals cross zero. Time-validation mean tie probability
moves from 27.80% to 27.43% at the lower weight, with 27.37% observed.
Winner-subset Log Loss improves relative to the original 260k, and true-tie
Log Loss stays lower than the 165k control on both splits. The default remains
165k. This ablation closed at F0 and time validation.

### Fixed equal blend of the 165k and lower-weight 260k models

Both parents fit their own training-side projection and score both answer
orders. The blend averages their aligned class probabilities at fixed
weights 0.5 and 0.5. Run the Compute 2.0 comparison with
`--expand-outside-window --blend-165k-with-260k --model-threads 24`.

| Validation | 165k | Lower-weight 260k | Equal blend | Blend minus 165k |
|---|---:|---:|---:|---:|
| F0 | 1.020989 | 1.020888 | 1.019693 | −0.001295 |
| F1 | 1.008559 | 1.008254 | 1.007294 | −0.001265 |
| F2 | 1.017870 | 1.017874 | 1.016734 | −0.001136 |
| Three folds, row weighted | 1.015807 | 1.015673 | 1.014575 | −0.001233 |
| 2025 time | 1.032468 | 1.032597 | 1.031501 | −0.000968 |

The three-fold prompt-group paired 95% intervals are [−0.001685, −0.000749]
against 165k and [−0.001583, −0.000649] against lower-weight 260k. The latter
comparison improves by 0.001099. Time validation improves by 0.000968 and
0.001097 against the two parents, with both intervals below zero. Relative
to 165k, the three-fold true-tie and long-answer Log Loss values fall by
0.020464 and 0.000686. A-win and B-win Log Loss values rise by 0.007577 and
0.007281. The blend leads offline validation and uses two fitted projections
and two LightGBM models for inference.

### Two 165k seeds sharing a character projection

Seeds 42 and 43 use the same 165k training design, labels, and weights and
equal probability weights. Each signed job reproduces the existing cross-data
blend to compare paired losses on the same rows.

| Validation | 165k seed 42 | 165k two seeds | Cross-data blend | Two seeds minus cross-data | Prompt-group paired 95% interval |
|---|---:|---:|---:|---:|---|
| F0 | 1.020989 | 1.021021 | 1.019693 | +0.001327 | [+0.000490, +0.002171] |
| 2025 time | 1.032468 | 1.032331 | 1.031501 | +0.000830 | [+0.000192, +0.001495] |

Both paired intervals against the 165k single model cross zero. The two-seed
model scores better on decisive subsets than the cross-data blend and worse
on true ties. The cross-data blend remains the leading offline candidate.
The two-seed comparison closed at F0 and time validation.

### Fold-trained Word2Vec matching features

The Word2Vec F0 run keeps the 165k training rows, E1 parameters, source
weights, character projections, and A/B swap protocol. A 48-dimensional
CBOW model fits on 20,000 sampled training battles and 15,503,497 tokens.
The four input columns are the two prompt-to-answer cosines, their signed
difference, and the answer-pair cosine distance.

The 165k control reproduced at 1.020989. Word2Vec scored 1.021293, a
paired difference of +0.000305 with a Prompt-group 95% interval of
[−0.000490, +0.001127]. A-win, B-win, true-tie and long-answer losses
all increased in the point estimates. Each field had known-vector
coverage above 99.6%. Embedding training and feature extraction took
174.2 seconds. The experiment closed at F0.

### Tie-dependent cross-data blend

The 165k model's predicted tie probability shifts the 260k mixing weight
within [0.25, 0.75]. The pilot chooses one of five slopes on predictions
from a prompt-group validation subset inside each training split. The F0
subset contains 6,058 official training battles. The time calibration uses
17,323 earlier 140k battles. Both parent models then refit on their full
outer training sets and reproduce the recorded equal-blend reference.

| Validation | Equal mix | Conditional mix | Conditional minus equal | Prompt-group paired 95% interval |
|---|---:|---:|---:|---|
| F0 | 1.019693 | 1.019682 | −0.000011 | [−0.000181, +0.000161] |
| 2025 time | 1.031501 | 1.031501 | 0 | [0, 0] |

F0 selects a slope of 1. The A-win and B-win losses improve by 0.000333
and 0.000430. Long-answer loss falls by 0.000362, and true-tie loss rises
by 0.000820. Time validation selects a zero slope and returns the exact
equal blend. The pilot closes at these two splits. The offline notebook
uses fixed equal weights.

### Staged projection and sparse character blend on Kaggle

The matched Kaggle Linux F0 comparison reproduced both parent models and
the blend at 1.019812. The staged projection lowered main-process peak RSS
from 16.29 GiB to 9.99 GiB and added 30.9 seconds to the full comparison.
Kaggle late submission `58760096` scored 1.00650 Public and 1.06130 Private,
improving on the previous character-SVD submission by 0.00873 and 0.00683.

Next, the fixed 10% sparse character model was mixed with the recorded
equal blend on the same validation rows. Both parent configurations were
frozen before the comparison. The sparse model fits batches of character
TF-IDF features for five passes over the 165k training fold.

| Validation | Equal mix | Plus 10% sparse | Delta | Prompt-group paired 95% interval |
|---|---:|---:|---:|---|
| F0 | 1.019812 | 1.018623 | −0.001189 | [−0.001714, −0.000674] |
| F1 | 1.006928 | 1.006644 | −0.000284 | [−0.000769, +0.000194] |
| F2 | 1.016643 | 1.016019 | −0.000624 | [−0.001081, −0.000149] |
| Three folds, row weighted | 1.014462 | 1.013762 | −0.000700 | [−0.000993, −0.000423] |
| 2025 time | 1.031591 | 1.030403 | −0.001188 | [−0.001573, −0.000802] |

The three-fold decisive and long-answer losses improve. True-tie loss rises
by 0.003424 across the three folds and 0.000982 on time validation. The
three-fold interval combines the independently resampled Prompt groups
using validation row counts.

### Keep the equal blend's tie probability

The Windows replay uses 16 persistent character workers, 24 LightGBM
threads, and the staged SVD projection. The comparison takes the 90/10
blend's conditional A/B odds and restores the equal blend's tie probability
on each row. Both replays reproduce the historical equal blend.

| Validation | Equal blend | 90/10 | Restored tie probability | Delta vs 90/10 | Prompt-group paired 95% interval |
|---|---:|---:|---:|---:|---|
| F0 | 1.019693 | 1.018505 | 1.018912 | +0.000407 | [−0.000029, +0.000854] |
| 2025 time | 1.031501 | 1.030312 | 1.030747 | +0.000436 | [+0.000149, +0.000724] |

The restored tie probability exactly matches the equal blend on ties.
Both splits favor the 90/10 blend overall. Character counting takes about
255 seconds per split and the full replays take 617.6 and 581.9 seconds.
Minimum system available memory in the 260k projection is 815 and 997 MiB.

### Replace the 165k branch with CatBoost

The fixed 45/45/10 blend replaces its first LightGBM with CatBoost 1.2.10.
The replacement uses the same 165k training design, 176 numeric features,
source weights, and answer-order protocol. It trains 500 symmetric trees
of depth 5 with learning rate 0.03 and 24 threads.

| Validation | 45/45/10 control | CatBoost replacement | Delta | Prompt-group paired 95% interval |
|---|---:|---:|---:|---|
| F0 | 1.018505 | 1.022390 | +0.003885 | [+0.003044, +0.004752] |
| 2025 time | 1.030312 | 1.033157 | +0.002845 | [+0.002268, +0.003401] |

The replacement fits take 32.4 and 38.2 seconds. The original blend leads in
both comparisons. The Kaggle offline check of that blend verifies all three
training digests, the three public sample rows, and zero answer-swap error.

### Prompt literals and sparse word n-grams

Adding 12 prompt coverage features for numbers, units, and code identifiers to
the 165k LightGBM raised Log Loss by 0.000452 on Windows F0 and 0.000041 on
Windows time validation. The matched Kaggle Linux deltas were -0.000068 and
-0.000122, with both intervals crossing zero. The coverage features were excluded
from the freeze.

The next comparison held the LightGBM parents and their 45/45/10 blend fixed.
It added word unigrams and bigrams to the 10% sparse classifier. The shared word
vocabulary comes from up to 4,096 official training rows per split, and IDF
comes from the 165k branch's training rows. The three text fields occupy
separate column blocks and retain answer-order symmetry.

| Windows validation | Character control | Character + word | Delta | Prompt-group paired 95% interval |
|---|---:|---:|---:|---|
| F0 | 1.018505 | 1.018368 | -0.000137 | [-0.000231, -0.000051] |
| F1 | 1.006953 | 1.006829 | -0.000124 | [-0.000239, -0.000021] |
| F2 | 1.016106 | 1.015898 | -0.000208 | [-0.000319, -0.000102] |
| Row-weighted development | 1.013854 | 1.013698 | -0.000156 | [-0.000214, -0.000095] |
| 2025 time | 1.030312 | 1.030251 | -0.000061 | [-0.000160, +0.000038] |

The 45,922 development rows show a long-answer delta of -0.000151 and a tie
delta of -0.000003. On time validation, long answers improved by 0.000070 and
ties worsened by 0.000139. The [new freeze](configs/ml_v1_e1_char_word_sparse_blend.json)
retains the original sparse notebook for comparison.

Kaggle late submission `58830231` scored **1.00527 Public** and **1.05999
Private**. Compared with the two-parent equal blend `58760096`, the deltas
were -0.00123 and -0.00131. The Kaggle comparison covers the combined
effect of adding the sparse branch and changing the tree weights from
50/50 to 45/45. The fixed 45/45/10 offline comparison above measures the
added word features within the sparse branch. Both Kaggle versions
used the same frozen training snapshots. [Scored Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-lmsys-e1-character-and-word-sparse-blend/versions/1)

### Sparse prompt and answer term matches

The match ablation adds two sparse blocks to the existing character and word
classifier, one for each answer. Each block multiplies the prompt and answer
TF-IDF values at shared word n-gram columns, then normalizes by row. Swapping
answers also swaps the blocks. All four target runs reproduced their Windows
controls with the existing training snapshots, model parameters, and 45/45/10
weights.

| Windows validation | Character and word control | Added term matches | Delta | Prompt-group paired 95% interval |
|---|---:|---:|---:|---|
| F0 | 1.018368 | 1.017996 | -0.000372 | [-0.000600, -0.000134] |
| F1 | 1.006829 | 1.006760 | -0.000069 | [-0.000311, +0.000176] |
| F2 | 1.015898 | 1.015862 | -0.000036 | [-0.000273, +0.000190] |
| Row-weighted development | 1.013698 | 1.013538 | -0.000160 | [-0.000301, -0.000024] |
| 2025 time | 1.030251 | 1.030218 | -0.000033 | [-0.000218, +0.000146] |

On development rows, A-win and B-win loss decreased by 0.000467 and 0.000523.
Tie loss rose by 0.000583 on development and by 0.000768 on time validation.
The scored freeze remains the character and word blend from `58830231`.

### Multinomial sparse classification head

The paired comparison uses the character and word freeze as its control.
It shares the fold-local vocabulary, TF-IDF, sample weights, two LightGBM
predictions, answer-order averaging, and 45/45/10 fusion. The candidate
uses three-class multinomial logistic regression with L2 and SAGA. The
SAGA penalty is scaled with `C = 1 / (alpha * oriented_training_rows)`.
The [sparse head code](scripts/compare_e1_sparse_character.py) stages the
training matrix in a disk-backed CSR and reports fit time, convergence,
sampled process working set, and available system memory.

| Windows validation | OvR blend | Softmax blend | Delta | Prompt-group paired 95% interval |
|---|---:|---:|---:|---|
| F0 | 1.018368 | 1.018194 | -0.000174 | [-0.000293, -0.000059] |
| F1 | 1.006829 | 1.006565 | -0.000264 | [-0.000379, -0.000150] |
| F2 | 1.015898 | 1.015660 | -0.000238 | [-0.000359, -0.000117] |
| Row-weighted development | 1.013698 | 1.013473 | -0.000225 | [-0.000294, -0.000157] |
| 2025 time | 1.030251 | 1.030076 | -0.000175 | [-0.000272, -0.000082] |

All four runs reproduced the scored configuration's historical Windows
controls exactly. Across 45,922 development rows, tie and long-answer losses
fell by 0.001099 and 0.000073. A-win and B-win losses rose by 0.000155 and
0.000183. On time validation, tie and long-answer losses fell by 0.001870 and
0.000266. The standalone sparse head's log loss rose on every split. SAGA
converged in 19–20 iterations, with 138–566 MiB of system memory available at
the lowest fit samples.

F1 passed on the second job, which raised the receiver's memory admission
threshold from 7,168 to 8,192 MiB and its timeout from 40 to 45 minutes. The
scored freeze is `58830231`.

### Streamed F1 softmax fit

The streamed fit keeps one answer orientation on disk and projects coefficients
and gradients onto the A/B symmetry of the augmented L2 objective. It reuses the
audited F1 ensemble probabilities and reproduces the OvR head's historical
loss before applying the 10% replacement. All 15,345 scores use the frozen IDs.

| F1 fit | Ensemble Log Loss | Sampled peak fit working set | Fit time |
|---|---:|---:|---:|
| Historical SAGA | 1.006565289 | 9.90 GiB | 441 s |
| Streamed L-BFGS | 1.006554309 | 1.21 GiB | 835 s |
| Streamed L-BFGS with scaled coordinates | 1.006564119 | 1.22 GiB | 1,682 s |
| Streamed L-BFGS with fixed stability criteria | 1.006563946 | 1.25 GiB | 1,804 s |

The first two streamed fits reached their iteration limit. The stability run
stopped at step 209 with an original-coordinate gradient maximum of 7.67e-6
and a five-step objective span of 5.51e-8. It improves on the OvR ensemble by
0.000265, with a prompt-group paired 95% interval of [-0.000380, -0.000151].

The separate full CPU notebook passed its signed offline check. The sparse
head reached the same stopping criteria at step 117 with 165,058 training
rows and a peak working set of 1.32 GiB. All three public sample IDs and
columns matched. Maximum probability-sum and A/B exchange errors were zero.
The full run took 2,158 seconds. The 260k SVD factorization recorded the
lowest available system memory at 223 MiB. The scored freeze is `58830231`.

### Streamed softmax on F0 and the 2025 time split

The frozen streamed solver met its gradient and objective stability criteria
at iteration 145 on F0 and 214 on time validation. The signed exports cover all
15,439 F0 IDs and 19,431 time IDs. They contain the equal tree blend, OvR head,
and streamed head probabilities in original A/B order. Replaying each fixed
45/45/10 mix reproduced its recorded score.

| Split | OvR Log Loss | Streamed Log Loss | Paired delta and 95% interval |
|---|---:|---:|---:|
| F0 | 1.018367772 | 1.018191776 | -0.000176 [-0.000295, -0.000063] |
| 2025 time | 1.030250933 | 1.030074160 | -0.000177 [-0.000273, -0.000084] |

F0 tie loss fell by 0.001711 and long-answer loss rose by 0.000130. On time
validation, tie and long-answer losses fell by 0.001879 and 0.000266.

The F0 weight screen froze the total answer-character boundaries at 2,550 and
6,076 using the outer training data. With the trees kept equal, five folds
grouped by prompt gave 1.018192 for a fixed 10% sparse weight, 1.017734 for
one fitted global weight, and 1.017774 for fitted weights in three length bins.
The length weights increased loss by 0.000040 relative to the fitted global
weight, with a paired 95% interval of [-0.000130, +0.000196]. The global fit
increased tie loss by 0.003110 relative to fixed weights. The streamed candidate
keeps 45/45/10.

### Blocked 260k SVD on F0

The signed F0 profile compared staged-matrix factorization with blocked reads
of the same 698,013 × 20,000 float32 matrix with 793,998,027 nonzeros. The staged
run came first and the blocked run reused its matrix. Both produced identical
component and training-projection fingerprints. The equal-tree probabilities
also matched the signed staged export on all 15,439 F0 rows exactly.

| Factorization | Time | Sampled peak working set | Minimum available system memory |
|---|---:|---:|---:|
| Staged CSR | 105.05 s | 6.91 GiB | 1,881 MiB |
| Blocked reads | 130.05 s | 1.12 GiB | 7,816 MiB |

The benchmark uses `--compare-blocked-projection`. It preserves the original
CSC accumulation order and the frozen randomized SVD settings.

The full streamed notebook with blocked SVD on the 260k parent passed offline
validation. The three public probabilities matched the previous streamed
notebook byte for byte. The streamed optimizer met its frozen stability
criteria at step 117 in both runs. Main-process peak working set fell from
7.95 GiB to 5.26 GiB. Minimum available system memory rose from 223 MiB to
3,240 MiB. Observed end-to-end times were 35:58 and 31:59 across the two runs.

### Task-dependent sparse weights using the shared five groups

The two LightGBM parents stayed equal. The frozen `lmsys-grouping-v1`
classifier assigned all 15,439 F0 rows, including 14,178 in general/mixed.
The F0 screen grouped its five calibration folds by prompt and shrank each
task weight toward the fold's global weight with a 128-prompt prior. The
independent OvR check fit weights on 17,323 early Arena140k OOF rows. Its
19,431 later validation rows shared zero prompts with the calibration panel.

| Panel and sparse head | Fixed 10% | Fitted global | Task weights | Task minus global, paired 95% interval |
|---|---:|---:|---:|---:|
| F0 OvR | 1.018368 | 1.018011 | 1.017723 | -0.000288 [-0.000531, -0.000061] |
| F0 streamed softmax | 1.018192 | 1.017734 | 1.017468 | -0.000266 [-0.000519, -0.000018] |
| Independent 2025 time OvR | 1.030251 | 1.029705 | 1.029684 | -0.000021 [-0.000062, +0.000022] |

On time validation the fitted global sparse weight was 20.92%. It reduced
overall loss by 0.000546 and increased true-tie loss by 0.002539 relative to
the fixed blend. The candidate keeps the fixed 45/45/10 weights.

### Streamed softmax validation across three folds and time

F2 replay reproduced the signed OvR head and preserved both tree predictions.
The frozen streamed optimizer met the joint stopping criterion at iteration
183. Its score matched the historical SAGA result within 0.000001. The
following results pair the fixed OvR and streamed ensembles on the same IDs.

| Panel | Rows | OvR Log Loss | Streamed Log Loss | Paired delta and 95% interval |
|---|---:|---:|---:|---:|
| F2 | 15,138 | 1.015898 | 1.015660 | -0.000238 [-0.000359, -0.000118] |
| Three development folds | 45,922 | 1.013698 | 1.013472 | -0.000226 [-0.000292, -0.000162] |
| 2025 time | 19,431 | 1.030251 | 1.030074 | -0.000177 [-0.000273, -0.000084] |

True-tie loss fell by 0.001107 in development and 0.001879 on time validation.
In the shared character-length tail, losses changed by +0.000067 in development
and -0.000065 on time validation. The reproducible candidate uses fixed
45/45/10, streamed softmax, and blocked SVD on the 260k parent.

### Keep the fixed ensemble's tie probability and fit the A/B weight

Normalize the tree and sparse forecasts over the two winning outcomes. Fit
their shared A/B weight using decisive labels, then allocate the fixed
ensemble's non-tie probability with that mixture. Tie probabilities remain
bit-identical. On the five-way Prompt cross-fit, F0 loss fell by 0.000709
for OvR and 0.000715 for streamed softmax. The time replay fit its OvR weight
on 17,323 early training-side OOF rows and lowered the later panel's loss by
0.000477 [-0.000759, -0.000185].

The streamed replication trained on the frozen inner split and exported
probabilities for the same 17,323 calibration rows. The tree and OvR controls
matched their archived probabilities exactly. The streamed optimizer met its
joint stopping criterion at iteration 203. The fitted conditional sparse
weight was 24.04%. Across 19,431 later rows, loss fell from 1.030074 to
1.029423 for a paired delta of -0.000651 [-0.001005, -0.000271]. True-tie
loss matched the baseline exactly. Fitting a full global weight reduced
overall loss by 0.000657 and increased true-tie loss by 0.000784.

The dedicated fixed-tie notebook passed a full signed CPU run with the blocked
260k SVD. Training and source checks matched the prior blocked notebook. The
three public sample tie probabilities matched exactly, and A/B probabilities
changed by up to 0.012555. Row sum and answer-swap errors were zero. The fixed
tie candidate took 28:42 and peaked at 5.26 GiB in the main process.

Kaggle late submission `58964621` scored **1.00450 Public** and **1.05917
Private**. The full fixed-tie version lowered the respective scores by
0.00077 and 0.00082 versus the OvR word freeze `58830231`.
[Scored Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-lmsys-e1-streamed-softmax-fixed-tie/versions/1)

The frozen formula was replayed on 45,922 development battles in the original
A/B order. F0, F1, and F2 scored 1.017486349, 1.006431171, and 1.015570195,
respectively. The row-weighted loss was 1.013160570. The 19,431-row later
time panel reproduced 1.029423115.

On November 30, the same later panel was used to compare two postprocessing
variants with the scored freeze. Tie-only calibration changed loss by
+0.00004726 [-0.00029807, +0.00039820]. High-confidence conditional A/B
calibration changed loss by -0.00031939 [-0.00064382, -0.00000028] and
preserved every tie probability. The intervals use 20,000 paired bootstrap
draws grouped by normalized prompt. Fitting and scoring prompts were disjoint.
Retain the scored configuration pending confirmation on development groups
that did not participate in the earlier diagnostics or candidate selection.

### Word SVD features for the 165k tree

The matched F0 run added 32 shared word TF-IDF projections for each text
field to the 165k parent. It kept the training weights, tree settings, and
fixed-tie blend formula. The archived branch predictions supplied the
260k and streamed components after the original controls were reproduced.
On 15,439 rows the ensemble Log Loss changed from 1.017486 to 1.017777,
a paired difference of +0.000290 [−0.000180, +0.000773]. True ties and the
common length tail improved by 0.000151 and 0.001471, respectively. The
ablation closed at F0, with submission 58964621 as the scored freeze.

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
## QLoRA integration snapshot · 2026-12-02

The [QLoRA release guide](qlora/README.md) links the frozen code, model revisions, data hashes, training records, hardware, timing, development scores, and late-submission receipts. The related training and scoring runs remain pinned to their original receipt fingerprints in each route. The branch integrates the Gemma and Qwen training history and packages the later deployment and distillation experiments for team reproduction.
