# FITE3010 Final Project Plan

> Version: 1.0  
> Date: 2026-11-02  
> Team: @Hungry-M (Role A) and @UssCuriosity (Role B)  
> Repository: `HKU-FITE3010-LMSYS-Chatbot-Arena`  
> Project deadline: 2026-12-01  
> Internal freeze: 2026-11-24  
> Internal completion target: 2026-11-29

This is the stable, team-facing source of truth for project direction, ownership,
and acceptance criteria. Daily execution details belong in a local planning file
outside this repository.

## 1. Scope and deliverables

The project predicts three outcomes for each prompt-response pair: response A
wins, response B wins, or the comparison is a tie. The required deliverables are:

- a reproducible repository with training and inference entry points;
- a valid Kaggle submission;
- a two-page report covering the method, validation, and failed attempts;
- leaderboard evidence and an error analysis;
- presentation materials.

Non-goals before the model freeze: chasing every public leaderboard idea,
training models without a reproducible validation result, or adding scope that
does not improve a graded deliverable.

## 2. Success criteria

- A non-trivial baseline is submitted by 2026-11-09.
- The final candidate has a fixed out-of-fold (OOF) log-loss result.
- At least four ablations are reported: exchange consistency, two-stage
  structure, calibration, and model blending.
- Every headline result is reproducible from a merged `main` commit.
- The report explains the final choice, ablation contribution, and major error
  modes.
- Public leaderboard feedback is used for final verification, not iterative
  parameter selection.

## 3. Grading priorities

| Component | Points | Strategy |
| --- | ---: | --- |
| Kaggle score | 12 | Build a reliable baseline, then improve only with OOF evidence |
| Novelty | 10 | Make S2BT explicit and support it with ablations |
| Code quality | 4 | Modular code, fixed seeds, tests, and a reproducible workflow |
| Analysis | 4 | Calibration, error buckets, failed experiments, and submission rationale |

Priority order: valid submission, trustworthy validation, clear novelty,
reproducibility, then leaderboard optimization.

## 4. Technical direction

### 4.1 Model ladder

| Stage | Model | Purpose |
| --- | --- | --- |
| M0 | Class-prior probabilities | Verify the submission path and log-loss floor |
| M1 | TF-IDF plus a linear model or LightGBM | Fast and stable lexical baseline |
| M1+ | Length, code ratio, refusal, repetition, and A/B similarity features | Behavioral and pairwise signals |
| M2 | DeBERTa-v3-small or a budget-appropriate Transformer | Semantic baseline |
| M3 | S2BT with A/B exchange augmentation | Core novelty |
| M4 | OOF-weighted blend of M1+ and M3, with calibration | Final candidate |

If compute is limited, keep the M1+ pipeline and calibration rather than starting
an unvalidated large-model fine-tune.

As of 2026-11-02, the reference model is a calibrated LightGBM model over 80
interpretable pairwise text features. Its prompt-grouped five-fold OOF log loss
is **1.024502** on 57,477 training rows. The official test file contains only
three rows, so every future model must be compared against this OOF result
rather than tuned on the public leaderboard.

### 4.2 Core contribution: S2BT

The proposed model decomposes the three-class problem into:

1. a symmetric tie probability;
2. a response-quality difference used to estimate the winner conditional on a
   non-tie;
3. reconstruction of the three output probabilities;
4. exchange augmentation and consistency checks for position bias;
5. OOF-fitted calibration and blending with the lightweight baseline.

The key evaluation question is not whether it beats a public notebook. The team
must show whether S2BT improves OOF log loss over a flat three-class model, and
whether that improvement survives alternative folds and calibration.

Prototype v0 (2026-11-02) passed exact exchange-consistency and
identical-response symmetry checks, but it was about 0.0068 log loss worse than
a flat model with exchange augmentation on controlled synthetic folds. S2BT
therefore remains an experimental contribution; it will not be described as the
final method unless real prompt-grouped OOF results support it.

### 4.3 Validation and submission protocol

- Primary metric: five-fold OOF multi-class log loss; accuracy is secondary.
- Use prompt-grouped folds when duplicate or near-duplicate prompts are present.
- Select features, hyperparameters, weights, and calibration using OOF data only.
- Freeze the model before examining a new public leaderboard score.
- Record OOF score, leaderboard score, runtime, hardware, and failure notes.
- Keep at most two final candidates and document the selection decision.

## 5. Ownership

### Role A: Modeling lead

- Transformer, S2BT, training, inference, calibration, and final blend.
- Cross-validation design, model selection, and final candidate.
- Experiment configurations and headline technical results.

### Role B: Feature and analysis lead

- Data audit, EDA, pairwise and behavioral features.
- Error analysis, reliability curves, ablation figures, and report.
- Presentation, leaderboard evidence, and independent submission checks.

### Shared responsibilities

- Every pull request receives one review.
- A second person reruns or inspects each headline result.
- Both members can execute the final inference workflow.
- One short weekly sync records decisions and blockers.

The default assignment is @Hungry-M as Role A and @UssCuriosity as Role B. Role
B owns analysis decisions for the report; Role A owns final model decisions.
Either assignment remains provisional until the teammate explicitly confirms it.

## 6. Milestones and decision gates

| Date | Required output | Gate |
| --- | --- | --- |
| 2026-11-02 | Repository, data access, valid submission path | No valid submission means no model expansion |
| 2026-11-09 | M1/M1+ OOF result and first real leaderboard entry | Stop expansion if it does not beat the prior baseline |
| 2026-11-16 | M2/M3 first version and exchange tests | Keep the hybrid route if the Transformer does not improve |
| 2026-11-21 | S2BT, calibration, blend, and four ablations | Do not promote a model without a repeatable OOF gain |
| 2026-11-24 | Final OOF, error analysis, and selected candidates | Model freeze |
| 2026-11-27 | Code, README, tests, report, and evidence | Only blocking fixes afterward |
| 2026-11-29 | Final submission and presentation check | Complete before the course deadline |

## 7. Definition of done

- `python -m pytest` passes from a clean environment.
- The main training and inference commands are documented.
- Data provenance and expected file names are documented.
- A generated submission passes the repository schema check.
- The final report links to the exact code commit and records its data split.
- Generated data, weights, caches, and submission files are absent from Git.

## 8. Main risks

| Risk | Mitigation |
| --- | --- |
| Limited GPU access | Start with lexical features; fine-tune only a small model |
| Leaderboard overfitting | Use OOF for all decisions; use the leaderboard once at the end |
| Position bias | Exchange augmentation and a symmetry test |
| Team dependency stalls | Maintain independent baseline and inference paths |
| Report left too late | Build result tables and figures with every experiment |
| Unclear deadline time | Treat 2026-11-29 as the completion deadline |

## 9. Change log

| Version | Date | Change |
| --- | --- | --- |
| 1.0 | 2026-11-02 | Initial team-facing plan and role split |
