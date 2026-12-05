# models/

Recommenders that learn from training data. Each notebook hands its top-K
lists to `evaluation/harness.py`, the same way the popularity baselines do.

Track B (this folder's owner) plans:

| File | What it does |
|---|---|
| `als.py` | shared code: ratings from confidence weights, Spark ALS, fold-in for new players, scoring |
| `01_als.py` / `.ipynb` | implicit ALS: compare confidence options, tune on validation, simulated cold players |

The content model and the blend are planned by their owners (see the sprint
plan); they may live here or in their own folder.

Reads: `<run>/features/` and `<run>/games/` only.
Writes: `<run>/models/<model>/` (factors, top-K lists) for the blend, bundles and the app.
