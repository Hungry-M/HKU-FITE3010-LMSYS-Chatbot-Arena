# LMSYS Fusion Evaluation

The `route/fusion` branch delivers ML + PE and tests whether ML and PE improve the four-way blend. The `route/qlora` branch owns Gemma + Qwen R dual-QLoRA delivery, inference optimization, and distillation. Fusion aligns versioned predictions and training split records and uses the frozen dual probabilities as its four-way reference.

| Candidate | Components | Comparison |
| --- | --- | --- |
| ML + PE | Official 45/45/10 ML (`58830231`) and frozen direct-scoring Gemma 12B PE | Each component alone and the fixed 50:50 blend. The original V1 75:25 blend supplies a cross-fold quality reference. |
| Dual QLoRA reference from `route/qlora` | 2,048-token expanded Gemma 4 E4B QLoRA and the delivered Qwen QLoRA checkpoint | Raw and frozen-calibrated Gemma, standalone Qwen, and fixed Gemma:Qwen weights of 75:25, 50:50, and 25:75 |
| Four-way | ML, PE, Gemma QLoRA, and Qwen QLoRA | Dual QLoRA, dual QLoRA + ML, dual QLoRA + PE, and ML + PE, all scored on the same rows |

The ML + PE candidate preserves the experiment on limited training compute. The dual QLoRA candidate measures how much each fine-tuned model adds to the other and provides the baseline for testing ML and PE on top. For the four-way candidate, start with a weighted average of the two fixed pair predictions. Try ML + PE group weights of 0%, 10%, 25%, 50%, and 100%. A free four-weight fit on the selection set can then show which components get weight. Verify any incremental gain with frozen weights on an independent development set and measure the cost of running every active component.

Freeze the input versions, question list, probability processing, and weights for each comparison. Track each model's training data and prompt groups, checkpoint, input order, failed outputs, and predicted probabilities. Join by `sample_id` and `fold`, with columns `p_A,p_B,p_tie` in the original answer order. When a route supplies a new snapshot, replace that input on the common questions and repeat the paired comparison. Fit any tuned weights on the selection split. Confirm the frozen candidate on independent development prompt groups before deployment evaluation. Keep the final holdout sealed.

The shared grouping protocol defines the length and task groups, the frozen-snapshot comparison, and the ablation matrix for grouped upstream predictions. [Grouping protocol](grouping.md)

## Snapshot status as of 2026-11-26

The archived ML + PE replays use the historical character-SVD LightGBM and the frozen Gemma 12B short-reasoning V1 with the fixed 1% probability floor. We report the F1 tail oversample separately.

| Development sample | Questions | ML | PE | 50:50 | 75:25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| F0 selection | 144 | 1.015019 | 1.211015 | 0.931198 | 0.947601 |
| F0 follow-up | 288 | 0.998254 | 1.346581 | 0.977130 | 0.963377 |
| F1 primary | 144 | 1.016690 | 1.390104 | 0.984361 | 0.975584 |

On the F1 primary sample, 75:25 minus ML was −0.041106 with a paired 95% interval of [−0.078839, −0.003898]. The 75:25 minus 50:50 interval spanned zero, so both weights remain candidates. The 75:25 F1 score comes from a retrospective replay of existing predictions.

The official 45/45/10 ML export for submission `58830231` was verified on the full F0 and F1 folds. Replacing historical ML on the same PE questions, with PE and both weights fixed, gave the following Log Loss.

| Development sample | Official ML | Official ML:PE 50:50 | Official ML:PE 75:25 |
| --- | ---: | ---: | ---: |
| F0 selection, 144 | 1.009469 | 0.929631 | 0.944834 |
| F0 follow-up, 288 | 1.001020 | 0.978641 | 0.965356 |
| F1 primary, 144 | 1.001520 | 0.981667 | 0.967928 |

The paired intervals for replacing historical ML span zero for both weights on all three samples. On F1 primary, the official 75:25 blend minus official ML alone was −0.033592 [−0.069414, +0.002473]. Keep both weights for confirmation. The 24 oversampled F1 tail questions are reported separately.

The subsequent replay used 512 F1 prompt groups held out from fusion weight selection and both V1 seeds archived by PE. It averages loss within each question across seeds, then weights the four length strata by the locked eligible F1 distribution. The weighted Log Loss was 0.985194 for official ML, 1.347754 for V1, 0.974362 for 50:50, and 0.957472 for 75:25. The 75:25 blend improved on ML by 0.027722 with paired 95% interval [−0.049487, −0.005304] for the signed difference. Its difference from 50:50 was −0.016890 [−0.038924, +0.004428]. Prioritize 75:25 for the limited-training-compute quality comparison and retain 50:50 as a reference. The 75:25 blend improved Log Loss on questions with a winner and increased it on true ties.

On a separate panel of 512 F2 prompt groups, official ML scored 1.027464. The frozen floor-only 75:25 blend scored 0.988236, a paired change of −0.039228 [−0.061829, −0.016692]. With the standalone tie calibration and the same V1 outputs, 50:50 scored 0.982226 and 75:25 scored 0.995557. The calibration change within 50:50 was −0.020336 [−0.047454, +0.006542]. Retain floor-only 75:25 as the cross-fold reference and treat calibrated 50:50 as a candidate selected on F2 for independent confirmation.

In the retrospective head-to-head, calibrated 50:50 minus floor-only 75:25 was +0.010921 [−0.002338, +0.023553] on F1 and −0.006010 [−0.019307, +0.007001] on F2. Keep floor-only 75:25 as the quality reference and retain calibrated 50:50 for sensitivity analysis. For deployment, reuse the PE route's direct-scoring outputs once the speed screen passes. Compare the faster blend against official ML and the quality reference on the same questions, then confirm the frozen candidate on independent development groups.

The full 512-question direct-scoring replay qualified the frozen 50:50 blend for confirmation. It scored 0.976941, with a paired difference from official ML of −0.050523 [−0.079300, −0.020919]. Its difference from the original 75:25 blend was −0.011294 [−0.038820, +0.015354]. The published direct PE runtime completed 511 valid outputs and projects to 6.35 hours on dual T4 for 25,000 questions. Independent development confirmation will compare the frozen fast blend with official ML. Deployment timing covers the full ML + PE Notebook.

The routing exploration reuses the original screening panel and both cached prediction streams. The rules are fixed before fitting weights. The first uses four bands of total decoded characters across the prompt and both responses, with cutoffs at 1,500, 4,500, and 12,000. The second splits at an official ML tie probability of one third. Fit each rule in five folds stratified by length and shrink each group's ML weight toward the fitted global weight by using the group fraction `n/(n+128)` for its departure from the global fit. Compare the cross-fitted predictions with a cross-fitted continuous global weight and with fixed 50:50. Reserve the new 512 groups for the fixed candidate's confirmatory comparison with official ML. Any routing candidate selected on the screening panel needs its own independent development groups.

| Weights | Weighted Log Loss | Paired difference from fixed 50:50 (95% interval) |
| --- | ---: | ---: |
| Fixed 50:50 | 0.976941 | — |
| Continuous global | 0.977255 | +0.000314 [−0.001168, +0.001806] |
| Four length bands | 0.980133 | +0.003192 [+0.000724, +0.005726] |
| Two ML tie-probability bands | 0.980098 | +0.003157 [+0.000260, +0.006067] |

Both routing rules also increased Log Loss relative to the cross-fitted continuous global weight, by 0.002879 and 0.002843 respectively. The continuous fit on all screening rows assigned 47.92% to ML. Keep fixed 50:50 as the deployment candidate. The intervals are conditional on the cross-fitted predictions from the original screening panel. Task-specific PE rubrics are a separate prompt experiment with the same blend weight across rubric variants.

The five-task rule scored 0.977377 on the same screening rows under the same cross-fitting scheme. Its paired difference from length routing was −0.002757 [−0.004575, −0.000925] and from continuous global weighting was +0.000122 [−0.000294, +0.000552]. The rule assigned 474 of 512 prompts to general or mixed, with 12 code, 5 math, 7 source transformation, and 14 creative prompts. The taxonomy supplies a common experimental interface. The initial classifier needs a label-blind coverage and accuracy audit before use in a deployment candidate.

On 12,403 eligible F1 prompt groups, the initial rule assigned 8.18% to specialized types. A single blinded Codex reviewer found 18 specialized tasks among 48 randomly sampled prompts. The rule classified four correctly, sent 13 to general or mixed, and assigned one to a different specialty. In a separate audit of eight predictions per specialty, 29 of 32 matched the reviewer. After excluding those 80 prompt groups, the experimental fallback raised specialized coverage from 7.93% to 8.67% over 12,323 groups. The additional 92 routes comprised 9 code, 22 source transformation, and 61 creative cases. A separate audit of eight newly routed predictions in each of those three classes found 21 of 24 matches. The same frozen F2 probabilities and cross-fitting procedure gave the fallback a Log Loss of 0.977667, with paired differences of +0.000291 [−0.000243, +0.000830] from v1 and +0.000726 [−0.000546, +0.002032] from fixed 50:50. Keep fixed 50:50 as the deployment candidate.

The locked confirmation used 512 additional F2 prompt groups with no overlap with the prior development panels. Official ML, direct PE, and the frozen 50:50 blend scored 0.999452, 1.025594, and 0.969018 after weighting by the eligible length distribution. The paired difference between 50:50 and ML was −0.030435 [−0.058596, −0.003032]. The unweighted difference was −0.054427 on questions with a winner and +0.033277 on true ties, whose interval spanned zero. The private offline dual-T4 run took 13 minutes 52 seconds and produced 511 valid outputs. The two PE-only runs project to 5.88 and 6.35 hours for 25,000 questions. Use the slower estimate for planning and measure the combined frozen ML + PE run against the eight-hour target before competition submission.

The 27 November private offline Kaggle profile completed and verified all three public submission rows. Official ML training and prediction on 25,000 timing inputs took 46 minutes. PE cold startup and scoring for the three public rows and locked 512-question panel took 13 minutes 45 seconds. All six controls passed, and one tail request used the uniform timeout fallback. Peak memory was 9,881 MiB per T4. The combined pipeline projects to 6 hours 32 minutes for 25,000 questions using the locked F2 length distribution, leaving about 1 hour 28 minutes against the internal target. [Kaggle v1](https://www.kaggle.com/code/hungrym/fite3010-ml-pe-fusion-offline-profile/versions/1)

The production-input preview reproduced all three public probability rows exactly. Kaggle late submission `58961416` completed with public and private Log Loss of **0.97246 / 1.03379**. The gains over official ML `58830231` were 0.03281 / 0.02620 and the gains over the separately calibrated PE submission `58939834` were 0.04233 / 0.05042. These are comparisons of complete Kaggle submission pipelines. [Production Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-ml-pe-fusion-late-submission/versions/1)

Replaying only the separately fitted F0 PE tie probability at fixed 50:50 changed the blend's Log Loss by −0.001766 [−0.004204, +0.000648] on the original F2 screen and −0.000969 [−0.003256, +0.001252] on the archived confirmation panel. The unweighted true-tie improvements were 0.014184 and 0.011518, while losses on decisive rows increased by 0.004799 and 0.003777. Retain the production 50:50 probabilities.

Replacing official ML `58830231` with the signed F2 export for `58964621` at the same PE calibration and 50:50 weights changed Log Loss by −0.000726 [−0.001841, +0.000415] on the screening panel and +0.000572 [−0.000730, +0.001826] on the confirmation panel. The new blend improved on its own standalone ML by 0.029751 on the confirmation panel. Keep the original production Fusion snapshot.

Selective PE was replayed on the same two 512-question F2 panels. Within each character-length band, questions with the smallest gap between the top two ML probabilities received PE. The selected questions used the frozen 50:50 blend, and the rest used ML alone. The paired 95% intervals reapply the quota within each length-stratified bootstrap sample. Positive differences indicate higher Log Loss.

| PE calls per 512 questions | Screening vs. full PE | Archived replay vs. full PE |
| --- | ---: | ---: |
| 384 (75%) | +0.024066 [+0.008688, +0.038806] | +0.000339 [−0.011185, +0.013479] |
| 256 (50%) | +0.035316 [+0.014894, +0.059205] | +0.003712 [−0.014883, +0.023634] |

Both rates exceeded the screening loss allowance of +0.005. At each call budget, the margin rule scored worse than the expected loss of uniform selection within length bands on the screening panel and better on the archived replay. Log Loss on questions with a winner increased on both panels. Keep full PE coverage at fixed 50:50 for deployment. Signed CPU replay `362e065a608141649ca5727705a9390d` used archived development predictions.

A paired private dual-T4 run compared PE prefill microbatches of 512 and 1,024 on the archived confirmation cohort of 512 F2 questions. Both arms held the logical batch, per-slot context, prompt, scoring, and calibration fixed and passed all six controls. The 1,024 microbatch reduced short-band elapsed time from 73.86 to 59.85 seconds. The other three bands took longer. Applying the same fixed costs to the two measured throughputs projects 6 hours 46 minutes and 6 hours 52 minutes for 25,000 rows. Valid outputs changed from 511 to 510, and peak memory per T4 increased from 9,881 to 10,669 MiB. Fixed 50:50 Log Loss changed from 0.969917 to 0.970016, a paired change of +0.000099 [−0.001510, +0.001627]. Keep the 512 microbatch. [Private Kaggle v1](https://www.kaggle.com/code/hungrym/fite3010-fusion-pe-microbatch-comparison/versions/1)

Fitting one temperature and one tie logit bias to the final 50:50 probabilities changed weighted Log Loss from 0.976941 to 0.972092 on the fitting panel. With parameters frozen, the second archived F2 panel changed from 0.969018 to 0.970649, a paired change of +0.001632 [−0.007024, +0.010101]. The weighted mean tie probability on that panel rose from 29.86% to 33.16%, against a weighted tie frequency of 28.94%. Keep the original blend probabilities. Signed CPU replay `235f1be819d34b76af6939d8744a8ef4` used the two historical 512-question panels.

On the same two 512-question F2 panels, the four-arm replay applied the newer ML export `58964621`, the frozen PE tie calibrator, or both, holding external weights at 50:50. The joint replacement changed weighted Log Loss by −0.002496 [−0.005110, +0.000159] on the screening panel and −0.000426 [−0.002900, +0.001962] on the archived replay. On the latter panel, the joint replacement scored 0.000543 higher than the PE-only replacement. Keep the original blend for deployment. Signed CPU replay `44cb29e8e4a14ed79f2bed958ce6a6d2` reproduced the three previously scored arms.

The 25,000-row ML profile overlapped PE requests for 12 minutes 7 seconds on a four-vCPU dual-T4 host. A repeat of the same 512 PE rows on the same session with ML idle gave a length-weighted throughput of 1.304 rows per second, compared with 0.999 during overlap. The three public probability rows matched exactly. One additional row used the PE timeout fallback during overlap. With the official out-of-fold ML probabilities, running PE during ML changed weighted Log Loss by +0.000660 [−0.000809, +0.002108] relative to running it alone. The projected saving of about 35 minutes assumes the observed throughput persists until ML completes. [Private Kaggle v1](https://www.kaggle.com/code/hungrym/fite3010-fusion-ml-pe-parallel-profile/versions/1)

The repeat set the ML feature worker cap to three and recorded four model threads on a four-vCPU dual-T4 host. Compared with the default parallel profile, ML took 54 seconds longer. Parallel PE throughput fell from 0.999 to 0.979 rows per second, retaining 75.2% of its same-session solo throughput versus 76.6% in the default run. Both concurrent arms used one timeout fallback and the three public rows matched exactly. Paired F2 Log Loss changed by −0.000822 [−0.002499, +0.000896]. Keep the default worker count for the parallel candidate and continue using the scored full-coverage submission for deployment. [Three-worker Kaggle v1](https://www.kaggle.com/code/hungrym/fite3010-fusion-ml-pe-parallel-workers3/versions/1)

The full-input parallel Notebook uses the default worker setting and the frozen 50:50 probabilities. Its private offline preview ran for 47 minutes 6 seconds, passed all six PE controls, and produced the same public submission file digest as `58961416` with zero fallbacks. The same Notebook v1 was submitted for hidden scoring on 28 November as `59012535`. It completed with public and private Log Loss of 0.97254 and 1.03380, respectively, up by 0.00008 and 0.00001 from `58961416`. The scoring receipt provides status and scores. The timing estimate still comes from the development profile. [Parallel production Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-ml-pe-parallel-late-submission/versions/1)

The 50:50 blend using ML `58964621` and PE `58939834`'s standalone calibration completed as submission `59160558`. Public and private Log Loss were **0.97099 / 1.03184**, lower than `58961416` by **0.00147 / 0.00195**. Its public-input dual-T4 preview took 59 minutes 32 seconds and passed all six PE controls. [Joint replacement Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-latest-ml-and-pe-50-50/versions/1)

On archived F2 groups, keeping both branch calibrations and adding a frozen conditional A/B temperature of 0.688938 after blending changed Log Loss by −0.012103 and −0.009846 on two separate length-weighted panels. A subsequent 512-group check used the natural task distribution and scored 0.994562 before and 0.995554 after the adjustment, a paired change of +0.000992 [−0.012020, +0.014808]. Tie probabilities stayed fixed. Keep the scored branch calibrations and the direct 50:50 blend. [Workspace evidence index](fusion-evidence.md#ml-pe)

On the locked 144 and 288 historical F0 groups, the dual QLoRA 25:75 baseline scored 0.850876 and 0.901795. Adding 10% historical V1 PE changed Log Loss by −0.007586 and −0.002880. Adding 5% ML and 5% PE changed it by −0.001668 and −0.003227. All four paired intervals span zero. Keep the four-way results as exploratory comparisons.

The 4,085 independent dual-QLoRA confirmation questions were audited against the three digest-verified training snapshots for production ML `58830231`. All 4,085 normalized prompt groups appear in the 94,917-row out-of-window Arena100k training snapshot. The official and clean Arena140k snapshots have zero matches. The external cohort supports the dual-model result. A production four-way confirmation requires a new development cohort screened against all four routes and prior weight-selection groups. Signed CPU audit `e68492d7d0834f6094b2d54551fbe56e` recorded the overlaps.

The four-way research pilot used the frozen R29 165k ML configuration and 1,024 external prompt groups. It excluded the 1,024 groups used for joint QLoRA preflight and distillation and reserved 2,037 groups from the same pool. Gemma and Qwen R reused archived raw swap-averaged probabilities at 25:75. Signed CPU run `7e468bb408ca4327bfb136b85de44d87` exported 1,024 single-order R29 predictions and verified zero overlap with both ML training snapshots. HKU GPU Farm job `144696` used two RTX 3090s and the frozen prompt, direct scoring, and F0 calibration from `58961416`. All six controls passed, and six long-tail questions used the frozen uniform fallback.

| Frozen pilot candidate | Log Loss | Difference from dual QLoRA and paired 95% interval |
| --- | ---: | ---: |
| Dual QLoRA, Gemma:Qwen R 25:75 | 0.959227 | — |
| 90% dual + 10% ML | 0.960913 | +0.001686 [−0.001540, +0.004693] |
| 90% dual + 10% PE | 0.960767 | +0.001540 [−0.001783, +0.004827] |
| 90% dual + 5% ML + 5% PE | 0.960378 | +0.001151 [−0.001631, +0.003830] |

The four-way score differed by −0.000535 [−0.002320, +0.001327] from dual + ML and by −0.000389 [−0.002267, +0.001416] from dual + PE. Against dual QLoRA, it improved the point estimate on 391 true ties by 0.003874 and raised the loss on 633 questions with a winner by 0.004255 [+0.000906, +0.007378]. The 82 long-tail questions had a difference of −0.002887 [−0.010961, +0.004732]. On the same rows, the separate 50:50 ML + PE arm scored 1.041042 versus 1.065850 for R29 ML, a paired difference of −0.024808 [−0.042133, −0.007226]. Signed CPU score `c7b613a1b2aa4b3b997b868b2d42f187` used 10,000 length-stratified paired bootstrap replicates. Keep dual QLoRA as the comparison baseline and reserve deployment testing for a candidate with an incremental gain. This external pool has supported prior dual-model comparisons and a Qwen calibration replay. The final course holdout stays sealed.

### Tie-probability gating

On the 1,024 groups, screen nine absolute dual tie-probability thresholds from 0.30 to 0.50 and four auxiliary weights of 5%, 10%, 20%, and 30%. Each of three families selected a threshold of 0.50 and a total auxiliary weight of 5%. For the joint family, ML and PE each receive 2.5%. The 73 triggered questions included 56 true ties. The ML-only family had the lowest gated Log Loss and was designated the primary comparison before scoring the 2,037 remaining groups. The baseline probabilities apply unchanged outside the gate.

| Frozen rule | Screening Log Loss difference | Reserve difference and paired 95% interval |
| --- | ---: | ---: |
| Gate with ML | +0.000782 | +0.000068 [−0.000374, +0.000476] |
| Gate with PE | +0.000880 | +0.000322 [−0.000062, +0.000681] |
| Gate with equal ML and PE | +0.000828 | +0.000187 [−0.000184, +0.000535] |

On the reserve, dual QLoRA scored 0.974858. The gate triggered on 150 of 2,037 groups, including 96 true ties. All three rules increased Log Loss on the 673 true ties and reduced it on the 1,364 questions with a winner. Reserve ML used the same R29 snapshot. PE ran on two T4s after the Farm request blocked on GPU allocation. All six PE controls passed, and two long-tail questions used uniform fallback. Signed CPU score `7d9bc89fda634e19a4028adc82dd3e54` used the frozen rules. Keep unmodified dual QLoRA for this snapshot. The final course holdout stays sealed.

An exploratory replay reversed the gate on the original 1,024 screening groups. It screened maximum dual tie probabilities from 0.10 to 0.30 in 0.025 increments and used the same four auxiliary weights. The 0.10 threshold triggered 44 questions and fell below the minimum of 52.

| Lowest screening loss in each family | Triggered | Difference from dual QLoRA and paired 95% interval |
| --- | ---: | ---: |
| `p_tie ≤ 0.30`, 10% ML | 602 | −0.001856 [−0.004916, +0.000934] |
| `p_tie ≤ 0.275`, 20% PE | 501 | −0.003530 [−0.008385, +0.001090] |
| `p_tie ≤ 0.30`, 15% ML + 15% PE | 602 | −0.003666 [−0.010255, +0.002589] |

All three selected rules reduced Log Loss on true ties and raised it on questions with a winner. For the joint rule, these changes were −0.037479 and +0.017219, respectively. The reported intervals use the same groups that selected the thresholds and weights. Signed CPU replay `b23869b318404ab4819a1c5c725bfb79` reused archived predictions. The deployment baseline remains the unmodified dual model.

Freeze the three low-tie rules with the joint rule as the primary comparison. Reuse the same 2,037 reserve groups and labels from the high-tie check. The unchanged dual baseline scored 0.974858.

| Frozen low-tie rule | Triggered | Reserve difference from dual QLoRA and paired 95% interval |
| --- | ---: | ---: |
| `p_tie ≤ 0.30`, 10% ML | 1,144 (56.2%) | −0.000595 [−0.002655, +0.001419] |
| `p_tie ≤ 0.275`, 20% PE | 902 (44.3%) | +0.000814 [−0.002250, +0.003724] |
| `p_tie ≤ 0.30`, 15% ML + 15% PE | 1,144 (56.2%) | +0.000717 [−0.003758, +0.005113] |

All three again improved Log Loss on the 673 true ties and raised it on the 1,364 questions with a winner. The joint rule changed loss by −0.032096 [−0.038697, −0.025765] and +0.016907 [+0.011152, +0.022504], respectively. Frozen R29 ML covered all 1,144 triggered questions with zero overlap with its training prompt groups. The private dual-T4 PE run took 27 minutes 6 seconds, passed six controls, and recorded six uniform fallbacks. Signed CPU score `514509d1c5b94121a835089799d1c607` included all 2,037 groups. Retain the dual model for deployment. [Private PE Notebook v1](https://www.kaggle.com/code/hungrym/fite3010-fusion-low-tie-gate-pe-reserve/versions/1)

### Tie-odds adjustment with fixed A/B ratio

Screen 56 eligible threshold and multiplier combinations on the 1,024 groups. The selected rule multiplies tie odds by 1.50 when the original dual tie probability is at most 0.275. This rescales A and B by the same factor and leaves all other rows unchanged. It reduced screening Log Loss by 0.009340. Freeze the rule before the same 2,037-group check.

| Reserve candidate | Log Loss | Difference from dual QLoRA and paired 95% interval |
| --- | ---: | ---: |
| Dual QLoRA | 0.974858 | — |
| Frozen low-tie ML gate | 0.974263 | −0.000595 [−0.002655, +0.001419] |
| Frozen tie-odds adjustment | 0.975163 | +0.000305 [−0.004627, +0.005150] |

The adjustment differed from the ML gate by +0.000899 [−0.003749, +0.005586]. It triggered on 902 reserve groups, including 209 true ties (23.17%). Mean predicted tie probability rose from 19.94% to 26.98% on those rows. The corresponding observed rate on the screening groups was 28.34%. On the reserve, true-tie Log Loss fell by 0.094741 and Log Loss on questions with a winner rose by 0.047201. The signed CPU check `63e988c3c3eb4f38885bb0babdbba5dd` reproduced both reference scores using the archived panel and ML probabilities. Retain the dual model. The final course holdout stays sealed.

Adding 10% official ML to raw expanded Gemma increased Log Loss by 0.002953 on F0 and 0.003109 on F1. With frozen-calibrated Gemma, the increases were 0.001854 and 0.002066. All four paired intervals were above zero, and the full-fold empirical optimum on each of those fixed blend lines was 0% ML. The F0 calibration comparison uses the fitting fold.

The Qwen R Arena 16k adapter is pinned to release `qwen-r-arena16k-4acfef26af`. The archived 15,439-question F0 export at 1,536 tokens with A/B swap averaging scored 0.890800 for Qwen R and 0.883512 for the fixed dual 25:75 blend. The full Qwen R training chain had zero normalized Prompt-group overlap with F0. Keep datasets, row-level predictions, and adapters in the experiment cache. [Dual QLoRA evidence](fusion-evidence.md#四路融合)

For candidates that run an extra large model on every question, use a 0.005 Log Loss improvement as the deployment reference and measure the full offline run against the eight-hour target.

Use Compute 2.1 for CPU joins, scoring, and paired replays. Reuse frozen inference outputs from the model routes. If an eligible Qwen panel needs new inference, use GPU Farm to reproduce the release setting. Use Kaggle for offline deployment validation of the shortlisted combination.
