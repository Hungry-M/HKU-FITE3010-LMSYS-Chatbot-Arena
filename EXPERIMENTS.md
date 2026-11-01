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
| M0 |  |  |  | prior | Class priors |  |  |  | Planned |
| M1 |  |  |  |  | TF-IDF baseline |  |  |  | Planned |
| M1+ |  |  |  |  | Behavioral features |  |  |  | Planned |
| M2 |  |  |  |  | Transformer baseline |  |  |  | Planned |
| M3 |  |  |  |  | S2BT |  |  |  | Planned |
| M4 |  |  |  |  | Calibrated blend |  |  |  | Planned |

## Ablation matrix

| Experiment | Exchange consistency | Two-stage head | Calibration | Blend | OOF log loss | Delta vs prior row |
| --- | --- | --- | --- | --- | ---: | ---: |
| Flat baseline |  |  |  |  |  |  |
| Plus exchange |  |  |  |  |  |  |
| Plus two-stage |  |  |  |  |  |  |
| Plus calibration |  |  |  |  |  |  |

## Failed attempts

| Date | Attempt | Observation | Decision |
| --- | --- | --- | --- |
|  |  |  |  |
