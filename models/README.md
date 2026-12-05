# models/

Recommenders that learn from training data. Each notebook hands its top-K
lists to `evaluation/harness.py`, the same way the popularity baselines do.

## Track B: ALS

| File | What it does |
|---|---|
| `als.py` | shared code: ratings, Spark ALS training, numpy scoring that skips owned games, fold-in for new players, saving |
| `01_als.py` / `.ipynb` | train ALS, score it with the harness next to the baselines, save the best run |
| `02_als_cold_start.py` / `.ipynb` | cold-player test: stand-in players left out of training, folded in with 1, 3, 5, 10 or all known games, scored next to popularity |

Run `01_als` after `evaluation/01_popularity_baselines` (it reads the baselines'
saved results for the comparison), then `02_als_cold_start` (it reuses the best
settings from `01_als`). Edit the `.py`; rebuild the notebook with
`python tools/build_notebook.py models/01_als.py`.

- Reads: `<run>/features/` and `<run>/games/` only (through the harness tables).
- Writes: `<run>/evaluation/als_*__<split>.json` (scores) and `<run>/models/als/`:
  `item_factors`, `user_factors`, `params.json`, `top_k` (evaluated lists) and
  `bundle_candidates` (top 200 per player, every owned game skipped, with
  `popularity_band`, `can_bundle`, `can_anchor`, `list_price` for the bundle step).
  `02_als_cold_start` writes `<run>/models/als_cold_start/` (`cold_start.csv`,
  `cold_start.png`, `results.json`); it covers a sample of players, so it stays
  out of `<run>/evaluation/`.
- Tests: `tests/test_als.py` (ratings, scoring, and fold-in checked against Spark's own factors).

The content model and the blend are planned by their owners (see the sprint plan).
