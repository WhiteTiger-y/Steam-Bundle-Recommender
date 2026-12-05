# models/

Recommenders that learn from training data. Each notebook hands its top-K
lists to `evaluation/harness.py`, the same way the popularity baselines do.

## Track B: ALS

| File | What it does |
|---|---|
| `als.py` | shared code: ratings, Spark ALS training, numpy scoring that skips owned games, fold-in for new players, saving |
| `01_als.py` / `.ipynb` | train ALS, score it with the harness next to the baselines, save the best run |
| `02_als_cold_start.py` / `.ipynb` | cold-player test: stand-in players left out of training, folded in with 1, 3, 5, 10 or all known games, scored next to popularity |
| `04_blend.py` / `.ipynb` | blend of ALS and popularity per player, ALS weight = played games / (played games + K); K grid on all players and on cold stand-ins; saves the chosen blend to `<run>/models/blend/` |
| `recommend_steam_id.py` | live demo: fetch one public Steam library, fold it into the saved ALS, print top picks and a 1 popular + 2 lesser-known bundle idea (`python models/recommend_steam_id.py <steam id or profile name>`, needs `STEAM_API_KEY`) |
| `03_gem_boost.py` / `.ipynb` | gem boost: ALS scores x `1 + strength x k / (players + k)`, a lift that fades as a game gets players; strengths scored by the harness, trade-off chart, optional boosted bundle candidates |

Run `01_als` after `evaluation/01_popularity_baselines` (it reads the baselines'
saved results for the comparison), then `02_als_cold_start` (it reuses the best
settings from `01_als`) and `03_gem_boost` (it reuses the saved ALS model). Edit the `.py`; rebuild the notebook with
`python tools/build_notebook.py models/01_als.py`.

- Reads: `<run>/features/` and `<run>/games/` only (through the harness tables).
- Writes: `<run>/evaluation/als_*__<split>.json` (scores) and `<run>/models/als/`:
  `item_factors`, `user_factors`, `params.json`, `top_k` (evaluated lists) and
  `bundle_candidates` (top 200 per player, every owned game skipped, with
  `popularity_band`, `can_bundle`, `can_anchor`, `list_price` for the bundle step).
  `02_als_cold_start` writes `<run>/models/als_cold_start/` (`cold_start.csv`,
  `cold_start.png`, `results.json`); it covers a sample of players, so it stays
  out of `<run>/evaluation/`.
  `03_gem_boost` saves each strength's scores to `<run>/evaluation/als_..._gem<strength>__<split>.json`,
  the trade-off to `<run>/models/gem_boost/` and, once a strength is chosen,
  `<run>/models/als_gem/bundle_candidates`.
- Tests: `tests/test_als.py` (ratings, scoring, and fold-in checked against Spark's own factors).

The content model and the blend are planned by their owners (see the sprint plan).
