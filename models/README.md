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
| `05_recommendations.py` / `.ipynb` | top-20 lists for every player (cold and empty libraries too) from the five chosen models, skipping every owned game, with `reason_type` and `because_item_id` (`reasons.py`); writes `<run>/models/recommendations/` and `<run>/models/chosen_models.json` for `python -m app.export` |
| `06_final_test.py` / `.ipynb` | the five chosen models scored once on the locked test games (set `RUN_TEST = True`); test vs validation table and chart in `<run>/models/final_test/`, results in `<run>/evaluation/*__test.json` |
| `07_bundles.py` / `.ipynb` | bundles for the app (Track A): per player up to 3 bundles of 3-5 games, one popular anchor + lesser-known (mid/niche) picks, at most 2 popular games; a lesser-known game moves up the candidate list when it has a co-play rule with the anchor (`RULE_BONUS`, 20 places) or brings a genre the bundle does not have yet (`GENRE_BONUS`, 20 places); inside a budget band (25th-75th percentile of the player's paid games x 4, widened up to 2x if needed); price = list total less the median discount of real game-only bundles in `bundle_data`; from the gem model's `bundle_candidates` (and top 20) and from the popularity list for every player; reads `<run>/models/bundle_rules/`, mining it first only if it is missing; writes `<run>/models/bundles/` (one row per bundle game) and `<run>/models/bundles_summary.json` |
| `bundles.py` | bundle rules: discount from `bundle_data`, budget bands, the builder with its co-play and genre bonuses (`Compatibility`), checks |
| `08_bundle_rules.py` / `.ipynb` | `bundle_reason`: FP-Growth (Spark MLlib) over each training player's 30 most-played priced games, single-game rules with lift >= 1.5 and confidence >= 10%; each bundle gets its strongest rule between two of its games (rules involving a lesser-known game first); reuses the rules saved in `<run>/models/bundle_rules/`, fills `bundle_reason` in `<run>/models/bundles/` and adds a `bundle_reason` section to `bundles_summary.json` |
| `bundle_rules.py` | FP-Growth transactions and rules, `load_or_mine` (saved rules first), picking a rule per bundle, the reason text |
| `reasons.py` | reason labels and the "because you played" game for each pick |
| `recommend_steam_id.py` | live demo: fetch one public Steam library, fold it into the saved ALS, print top picks and a 1 popular + 2 lesser-known bundle idea (`python models/recommend_steam_id.py <steam id or profile name>`, needs `STEAM_API_KEY`) |
| `03_gem_boost.py` / `.ipynb` | gem boost: ALS scores x `1 + strength x k / (players + k)`, a lift that fades as a game gets players; strengths scored by the harness, trade-off chart, optional boosted bundle candidates |
| `09_player_segments.py` / `.ipynb` | proposal objective 3: k-means player segments (library size, hours, backlog share, playtime concentration, genre shares; training data only), k by silhouette, stability by ARI; writes `<run>/models/segments/` |
| `10_beyond_accuracy.py` / `.ipynb` | proposal objectives 5-7: list diversity (ILD), exposure (bands, catalog, Gini, developers), engagement proxy, bundle genre mix and co-play reasons, revenue scenario; reads saved lists only; writes `<run>/models/beyond_accuracy/` |
| `11_confidence_intervals.py` / `.ipynb` | 95% intervals for the final-test hit rates and for the gaps between models; reads the saved test results only (no Spark, no new scoring); writes `confidence_intervals.csv`, `model_differences.csv` and a chart to `<run>/models/final_test/` |
| `insights.py` | helpers for 09, 10 and 11 |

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
  `tests/test_bundles.py` (discount, budgets, bundle rules, co-play and genre bonuses, checks),
  `tests/test_bundle_rules.py` (FP-Growth transactions and rules, rule per bundle, reason text).
- `07_bundles` runs after `05_recommendations` and needs `bundle_data.json(.gz)` in `raw_dir`.
- `08_bundle_rules` runs after `07_bundles`; rerunning 07 empties `bundle_reason` again, so rerun 08 after it.
- To mine new rules, delete `<run>/models/bundle_rules/` and rerun 07 and 08.
