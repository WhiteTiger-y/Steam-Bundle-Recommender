# models/

Recommenders that learn from training data. Each notebook hands its top-K
lists to `evaluation/harness.py`, the same way the popularity baselines do.

## Track B: ALS

| File | What it does |
|---|---|
| `als.py` | shared code: ratings, Spark ALS training, numpy scoring that skips owned games, fold-in for new players, saving |
| `01_als.py` / `.ipynb` | train ALS, score it with the harness next to the baselines, save the best run |

Run it after `evaluation/01_popularity_baselines` (it reads the baselines' saved
results for the comparison). Edit the `.py`; rebuild the notebook with
`python tools/build_notebook.py models/01_als.py`.

- Reads: `<run>/features/` and `<run>/games/` only (through the harness tables).
- Writes: `<run>/evaluation/als_*__<split>.json` (scores) and `<run>/models/als/`:
  `item_factors`, `user_factors`, `params.json`, `top_k` (evaluated lists) and
  `bundle_candidates` (top 200 per player, every owned game skipped, with
  `popularity_band`, `can_bundle`, `can_anchor`, `list_price` for the bundle step).
- Tests: `tests/test_als.py` (ratings, scoring, and fold-in checked against Spark's own factors).

The content model and the blend are planned by their owners (see the sprint plan).
