# Contributing

The repository is maintained by a two-person team. Keep `main` runnable and
make every result traceable to a commit.

## Branches and pull requests

- Create features from `feat/<short-topic>`.
- Create experimental work from `exp/<short-topic>`.
- Use small, focused pull requests with one reviewer.
- Do not merge generated data, model weights, caches, or submission CSVs.
- A model result is eligible for the report only after it is present on `main`.

## Commit messages

Prefer imperative, scoped messages:

```text
feat(data): add grouped fold manifest
feat(model): implement symmetric two-stage judge
exp(calibration): compare temperature scaling on OOF predictions
fix(submission): reject rows that do not sum to one
docs(report): add validation protocol
```

## Experiments

Every meaningful run must be added to `EXPERIMENTS.md` with:

- commit hash;
- owner and date;
- data checksum and fold version;
- model and feature configuration;
- OOF log loss;
- leaderboard score, when available;
- runtime and hardware;
- status and conclusion.

Do not compare runs that use different fold definitions without stating it.

## Data and artifacts

- Competition data lives under `data/raw/` and is never committed.
- Intermediate data lives under `data/processed/` and is ignored.
- Model weights live under `artifacts/models/` and are ignored.
- Keep a checksum manifest for downloaded or generated data.
- Never commit credentials, Kaggle tokens, or private API keys.

## Code expectations

- Keep reusable logic under `src/arena/`; scripts should be thin entry points.
- Fix and record random seeds.
- Add a fast test for schema and symmetry invariants.
- Use clear English identifiers, docstrings, and comments.
- Notebooks must be executable from top to bottom before merging.

## Review checklist

- [ ] The change has a clear experiment or engineering purpose.
- [ ] Tests pass and a smoke command is documented.
- [ ] Data splits or model metrics are recorded.
- [ ] No generated or private files are included.
- [ ] The other team member can reproduce the key result.
