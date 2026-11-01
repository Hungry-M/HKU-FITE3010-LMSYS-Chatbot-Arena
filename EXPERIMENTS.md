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
| M0 |  |  |  | prior | Class priors |  |  |  | Planned |
| M1 |  |  |  |  | TF-IDF baseline |  |  |  | Planned |
| M1+ |  |  |  |  | Behavioral features |  |  |  | Planned |
| M2 |  |  |  |  | Transformer baseline |  |  |  | Planned |
| M3 |  |  |  |  | S2BT |  |  |  | Planned |
| M4 |  |  |  |  | Calibrated blend |  |  |  | Planned |

## Ablation matrix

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
