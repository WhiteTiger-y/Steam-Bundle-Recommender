# models/

Recommenders that learn from training data (Track B). Each notebook hands its
top-K lists to `evaluation/harness.py`, the same way the popularity baselines do.

Planned files (edit the `.py`; the `.ipynb` is built by `tools/build_notebook.py`):

| File | What it does |
|---|---|
| `als.py` | shared code: ratings from confidence weights, Spark ALS, fold-in for new players, scoring |
| `01_als.py` / `.ipynb` | implicit ALS: compare confidence options, tune on validation, simulated cold players |
| `02_content.py` / `.ipynb` | content model: tag vectors per game, genre taste per player |
| `03_blend.py` / `.ipynb` | blend of ALS and content, weighted by player and game history |

Reads: `<run>/features/` and `<run>/games/` only.
Writes: `<run>/models/<model>/` (factors, top-K lists) for `bundles/` and `app/`.
