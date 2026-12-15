# Bundle rules, Insights page and Docker: what changed and what it did

December 12, 2026 · branch `feature/steam-2026-live`

This update follows the team's review suggestions. Bundles now favor games that go together, the dashboard has an Insights page, and the project can run in Docker. Player groups are ready in the app but still need the output of `models/09_player_segments`.

## Status

| Suggestion | Status |
|---|---|
| Bonus for a co-play rule with the anchor, and for a new genre | Done for the 2016 and 2026 builders |
| Dashboard: co-play patterns | Done |
| Dashboard: run time per pipeline stage | Done |
| Dashboard: player groups | Page ready, data missing (see [Still open](#still-open)) |
| Docker Compose | App works; pipeline tested on a small sample only |

## 1. Bundles favor games that go together

Before, a bundle took the highest-ranked games that fit the budget. Now a game moves up the candidate list when it suits the bundle:

| Bonus | When it applies | Size |
|---|---|---:|
| Co-play | An FP-Growth rule links the game to the bundle's first game | 20 places |
| New genre | The game brings a genre the bundle does not have yet | 20 places |

The hard limits did not change: budget, bundle size, no owned games, and no game twice for one player and model. With both bonuses set to zero, the 2016 builder returned exactly the saved bundles on a sample of 4,000 players.

No 2016 rules were retrained. The notebooks read the 17,402 saved rules and mine new ones only if a run has none. For the 2026 benchmark, a separate set of 4,366 rules was mined from the pilot players, so no held-out account contributes to its own test.

### 2016 results (all players in the run)

| Bundles from | Measure | Before | After |
|---|---|---:|---:|
| ALS + gem boost | Bundles with a co-play reason | 45.7% | 58.5% |
| ALS + gem boost | Bundles within the player's budget | 94.3% | 95.8% |
| Popularity | Bundles with a co-play reason | 30.7% | 64.8% |
| Popularity | Bundles within the player's budget | 88.5% | 96.2% |

On the 4,000-player sample, genres per bundle rose from 4.65 to 5.22, and the mean ALS score of the chosen games fell from 0.4603 to 0.4559.

### 2026 results (702 held-out test accounts)

Hits count the players whose hidden game appeared in any of their bundles. Diversity is the average share of genres that two games in a bundle do not have in common.

| Budget | Model | Hits before | Hits after | Diversity before | Diversity after | Bundles with a co-play pair, after |
|---|---|---:|---:|---:|---:|---:|
| Default | Popular | 86 | 81 | 73.7% | 78.2% | 31.1% |
| Default | ALS + discovery | 112 | 100 | 71.2% | 74.1% | 19.4% |
| Default | Blend | 109 | 99 | 71.7% | 74.6% | 21.3% |
| $15–$25 | Popular | 72 | 68 | 74.5% | 78.9% | 31.0% |
| $15–$25 | ALS + discovery | 102 | 100 | 71.2% | 74.4% | 20.3% |
| $15–$25 | Blend | 105 | 98 | 71.8% | 74.9% | 20.7% |

**Hits fell in all six comparisons, while diversity rose by 3 to 5 percentage points.** The report should present this as a trade-off, not as an accuracy gain. Every account still received a complete set of bundles, with no owned or repeated games.

The same bonus values are used for both years. On the 702 validation accounts they changed hits by between -7 and +5. They were not adjusted after the test result. The share of co-play pairs was not measured on the test accounts before the change. See the [bundle benchmark](steam_2026/bundle_benchmark_2026.md) for the full protocol.

## 2. Insights page

| Tab | Content |
|---|---|
| Player groups | Group sizes and profiles, plus the selected player's group in the Library. Shows a notice until the data arrives. |
| Games played together | The 17,402 co-play rules, sorted by lift, with filters for one game, minimum support and lesser-known games |
| Pipeline run time | Time per stage, as a chart and a table |

These tabs use optional export tables, so older exports still work. The **Comparison → 2026 · Bundles** view also gained the co-play share and genres per bundle. A chart there that drew its three rows on top of each other is fixed.

### Run times

Full 2016 data on a 10-core Apple Silicon Mac, Spark `local[4]`, 4 GB driver memory:

| Stage | Seconds |
|---|---:|
| `cleaning/01_load_sources` | 110 |
| `cleaning/02_game_cleaning` | 23 |
| `cleaning/03_user_cleaning` | 103 |
| `evaluation/01_popularity_baselines` | 62 |
| `models/01_als` | 132 |
| `models/02_als_cold_start` | 238 |
| `models/03_gem_boost` | 97 |
| `models/04_blend` | 211 |
| `models/05_recommendations` | 93 |
| `models/07_bundles` | 100 |
| `models/08_bundle_rules` | 7 |
| **Total** | **1,174 (19 min 34 s)** |

Each stage was timed once, and the later ones ran while the demo app was also in use. The total leaves out FP-Growth mining, because the saved rules were reused, and the final test, which is scored only once.

## 3. Docker

```sh
docker compose up app                                      # mock data, http://localhost:8501
STEAM_APP_DATA_DIR=data/app_export docker compose up app   # the shared export
docker compose run --rm pipeline cleaning/01_load_sources.py
```

The app container started and passed its health check with mock data. The pipeline container ran the first two cleaning steps on a 200-player sample. A full run in Docker has not been tested.

## 4. Checks

- The full test suite passed (386 tests). After two later display fixes, the 30 related tests passed again.
- The new export passes the data contract. Its player, game, recommendation and metric tables are identical to the earlier export.
- The Insights and Comparison pages were opened in a browser with the new export, without errors.

## Where things are

| What | Where |
|---|---|
| Bundle rules | `models/bundles.py`, `models/bundle_rules.py`, `models/07_bundles`, `models/08_bundle_rules` |
| Live 2026 bundles | `app/live_bundles.py`, `app/live_model.py` |
| Insights page | `app/pages/7_Insights.py`, `app/insights.py` |
| Export and data contract | `app/export.py`, `app/contract.py`, [data contract](data_contract.md) |
| Stage timing | `tools/time_stages.py` |
| Docker | `Dockerfile`, `docker-compose.yml` |
| New export (not in Git) | `data/app_export_new/` |
| New 2016 bundles and the rules used (not in Git) | `data/cleaned_data/bundles_coplay_20261205T005712Z_d4e4107d/` |

## Still open

1. **Player groups.** The app needs `segments/players.parquet` and `segments/profiles.csv` from a run of `models/09_player_segments`. They were not in the shared `app_export`. Once they are in `<run>/models/segments/`, export the run again.
2. **Shared export.** The team's `app_export` still has the old 2016 bundles. Replace it with the new export so that everyone sees the same results.
3. **Pull request.** The branch is on GitHub, but there is no pull request to `main` yet.
