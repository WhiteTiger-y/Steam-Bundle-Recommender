# Track B numbers

Every Track B number used on the slides, with the file it comes from. Written by
`python docs/presentation/make_charts.py`; do not edit by hand.

Run: `20261205T005712Z_d4e4107d`. File paths are inside that run folder, which is on the team Drive, not on GitHub.

**hit@20** = the share of players whose hidden game is in their 20 recommendations.

## Final test

Scored once on the locked games (59,356 players). Source: `models/final_test/final_test.csv`.

| Model | 3-9 games | 10-19 | 20+ | All players | NDCG@20 | Lesser-known hits | Catalog used | Validation, all |
|---|---|---|---|---|---|---|---|---|
| Popular | 37.5% | 32.3% | 23.5% | **27.2%** | 0.141 | 0.0% | 1.6% | 26.4% |
| Genre | 30.6% | 28.7% | 20.8% | **23.7%** | 0.122 | 0.0% | 2.6% | 23.1% |
| ALS | 43.8% | 43.9% | 35.4% | **38.1%** | 0.190 | 3.5% | 14.3% | 38.0% |
| ALS + gem | 42.6% | 42.5% | 32.8% | **36.0%** | 0.178 | 10.0% | 23.3% | 35.7% |
| Blend | 42.5% | 42.3% | 34.6% | **37.1%** | 0.185 | 6.0% | 22.8% | 36.6% |

### How sure are we? (95% intervals)

Source: `models/final_test/confidence_intervals.csv` and `model_differences.csv`. Differences use an
unpaired interval, which is wider than a paired one would be, so these are cautious.

| Model | hit@20 | 95% interval |
|---|---|---|
| Popular | 27.2% | 26.8% to 27.5% |
| Popular in your genre | 23.7% | 23.3% to 24.0% |
| ALS | 38.1% | 37.7% to 38.5% |
| ALS + gem boost | 36.0% | 35.6% to 36.3% |
| Blend (final) | 37.1% | 36.7% to 37.5% |

| Comparison | Difference (95% interval) |
|---|---|
| ALS - Popular | +11.0 points (+10.5 to +11.5) |
| Blend - Popular | +10.0 points (+9.4 to +10.5) |
| Blend - ALS | -1.0 points (-1.6 to -0.5) |

The intervals cover which players were sampled. They say nothing about other years or other countries.

## New players (validation)

hit@20 for stand-in players left out of training, when only 1, 3, 5 or 10 of their games are known.
Source: output of `models/04_blend.html`. `models/als_cold_start/` has slightly different ALS numbers
because it was run with alpha 10, before alpha 20 was chosen; do not mix the two.

| Known games | ALS alone | Blend (K = 10) | Popular |
|---|---|---|---|
| 1 | 9.9% | 25.2% | 24.7% |
| 3 | 15.0% | 24.9% | 24.7% |
| 5 | 18.0% | 24.3% | 24.7% |
| 10 | 24.0% | 26.1% | 24.7% |

## Choosing K for the blend (validation)

ALS weight is `n / (n + K)` for a player with `n` played games. Source: `evaluation/blend_als_pop_K*__validation.json`.
K = 5 is slightly better for all players; K = 10 was chosen because it is better for new players.

| K | 3-9 | 10-19 | 20+ | all players |
|---|---|---|---|---|
| 0 | 43.0% | 42.2% | 32.5% | 35.7% |
| 2 | 43.8% | 44.0% | 33.3% | 36.7% |
| 5 | 42.2% | 43.0% | 34.1% | 36.8% |
| 10 | 41.9% | 41.3% | 34.2% | 36.6% |
| 20 | 41.3% | 40.1% | 34.0% | 36.2% |
| 40 | 40.3% | 38.7% | 33.1% | 35.1% |

## Gem boost (validation)

Source: `models/gem_boost/gem_boost.csv`. Chosen strength: 4.

| Strength | hit@20 | Lesser-known hits | Mid-band share | Niche share | Catalog used |
|---|---|---|---|---|---|
| 0 | 38.0% | 3.3% | 2.7% | 0.01% | 14.3% |
| 4 | 35.7% | 9.7% | 13.5% | 0.20% | 23.3% |
| 8 | 31.3% | 13.8% | 30.1% | 0.77% | 26.7% |
| 16 | 22.0% | 16.5% | 55.6% | 2.91% | 29.1% |

## Variety and reach (top-20 lists, all players)

Source: `models/beyond_accuracy/lists.csv`. Genre variety is 0 when all games in a list share the same
genres and 1 when none do.

| Model | Players served | Genre variety | Different games shown | Developers shown | Typical hours |
|---|---|---|---|---|---|
| Popular | 87,626 | 0.70 | 195 | 142 | 17.4 |
| Popular in your genre | 87,626 | 0.62 | 308 | 243 | 14.7 |
| ALS | 68,251 | 0.72 | 1,746 | 1,071 | 10.8 |
| ALS + gem boost | 68,251 | 0.71 | 2,785 | 1,637 | 9.7 |
| Blend (final) | 87,626 | 0.71 | 2,694 | 1,605 | 15.2 |

## Bundles

Source: `models/bundles_summary.json` and `models/beyond_accuracy/bundles.csv`. These are the bundles built
before co-play was added to the ranking; co-play only explains them.

| Model | Players | Bundles | Games each | Lesser-known | In budget | Median price | With co-play reason | Median lift |
|---|---|---|---|---|---|---|---|---|
| ALS + gem boost | 61,576 | 180,001 | 4.2 | 76% | 94% | $52.45 | 46% | 3.67 |
| Popular | 87,439 | 261,151 | 4.7 | 79% | 88% | $42.70 | 31% | 1.74 |

- Bundle discount: 25%, the median of 126 real 3-5 game bundles.
- Co-play rules: 17,402, from 60,180 players.
- What-if, not a forecast: if 5% of players bought their top gem bundle, they would spend about
  $167,265, with 71% going to lesser-known games
  (`models/beyond_accuracy/revenue_scenario.csv`).

## Player groups

Source: `models/segments/summary.json` and `reason_mix_by_segment.csv`. k = 3,
silhouette 0.36, agreement across seeds 0.66:
a continuum, not sharp types.

| Group | Players | Share | Popular picks in the blend |
|---|---|---|---|
| Empty library | 18,601 | 21% | 100% |
| Small library, one-game focus, Simulation fans | 7,731 | 9% | 78% |
| Small library, one-game focus, Free to Play fans | 17,839 | 20% | 67% |
| Big library | 42,683 | 49% | 2% |
| Owns games, never played | 772 | 1% | 100% |
