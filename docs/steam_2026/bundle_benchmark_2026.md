# 2026 bundle benchmark

Open **Comparison → 2026 · Bundles** in Streamlit. Switch between the default price tiers and a fixed $15–$25 budget after discount. The neighboring **2026 · Models** view shows top-20 recommendations on the same test accounts. The historical tab uses a different experiment.

## Protocol

We replay 702 test accounts excluded from the 2026 pilot fit. The benchmark checks that no held-out account occurs in the pilot ratings. It removes the single test target from each library before computing genre preferences, ownership exclusions and the ALS user vector. The scorer uses the pilot game factors, popularity counts and genre baselines. The selected settings come from validation.

Each account receives up to three bundles per style for each model. Popular, ALS + discovery and Blend use the [same builder as the app](../../app/live_bundles.py). The Popular baseline ranks by player count but receives the same genre adjustment for Explore and the same pricing rules. The ALS + discovery option uses unboosted ALS for Best Match and Budget, and boosted ALS for Explore. Blend uses the mixed ranking throughout. There are no manually selected likes or exclusions in this experiment.

The default scenario requests one Cheap, Medium and High option per style. The limited scenario requests three options in each style within the same $15–$25 window. Both use the simulated 25.03% discount. Each model starts with a fresh set of candidates. A game may appear in several models, but only once within a player's results for one model and scenario.

## Recorded results

Run `2026-02faff9dc0d1` includes 7,688 paid candidates. Of 702 hidden targets, 502 were eligible for the paid catalog. The other 200 count as misses in the overall hit rate.

| Budget | Model | Hits | Overall hit rate | Eligible hit rate | Coverage | Diversity | Discovery share | Co-play share | Genres per bundle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | Popular | 81 | 11.54% | 16.14% | 2.97% | 78.22% | 50.00% | 31.05% | 6.16 |
| Default | ALS + discovery | 100 | 14.25% | 19.92% | 34.25% | 74.09% | 50.87% | 19.39% | 6.04 |
| Default | Blend | 99 | 14.10% | 19.72% | 30.62% | 74.59% | 50.60% | 21.27% | 6.05 |
| $15–$25 | Popular | 68 | 9.69% | 13.55% | 2.60% | 78.89% | 50.00% | 31.04% | 6.06 |
| $15–$25 | ALS + discovery | 100 | 14.25% | 19.92% | 33.00% | 74.40% | 50.47% | 20.34% | 6.04 |
| $15–$25 | Blend | 98 | 13.96% | 19.52% | 29.49% | 74.94% | 50.38% | 20.66% | 6.04 |

Each model produced 6,318 bundles per scenario. All 37,908 bundles passed the ownership and uniqueness checks. The default scenario covered every style and tier for every account. All 18,954 limited bundles fell within the price window.

ALS + discovery and Blend are within two hits of each other under both budgets, so there is no reliable winner between them. Both personalized methods covered a much larger share of the catalog than Popular.

### Effect of the co-play and genre bonuses

The builder moves a game up the candidate list by 20 places when an FP-Growth rule links it to the bundle's first game, and by 20 places when it brings a genre the bundle lacks. The same values are used for the 2016 bundles. The rules used here were mined from the pilot players only, so no held-out account contributes to them. On the 702 validation accounts the bonuses changed hits by between -7 and +5 per model and scenario. The test accounts had already been scored once with the earlier builder, and were scored once more with the new one. The bonuses were not adjusted afterwards.

| Budget | Model | Hits before | Hits after | Diversity before | Diversity after |
|---|---|---:|---:|---:|---:|
| Default | Popular | 86 | 81 | 73.65% | 78.22% |
| Default | ALS + discovery | 112 | 100 | 71.21% | 74.09% |
| Default | Blend | 109 | 99 | 71.71% | 74.59% |
| $15–$25 | Popular | 72 | 68 | 74.47% | 78.89% |
| $15–$25 | ALS + discovery | 102 | 100 | 71.17% | 74.40% |
| $15–$25 | Blend | 105 | 98 | 71.78% | 74.94% |

Hits fell in all six comparisons while bundles became more varied. This is a trade-off: the bonuses favor games that fit together over the highest-ranked games.

## Reading the metrics

| Metric | Definition |
|---|---|
| Bundle hit rate | Players whose hidden game occurs in any returned bundle divided by all 702 test players. Missing bundles remain in the denominator. |
| Eligible hit rate | Same hits divided by targets eligible for the paid candidate pool before applying any budget. |
| Catalog coverage | Distinct games returned across players divided by the eligible paid pilot catalog. |
| Genre diversity | For each pair in a bundle, one minus the number of shared genres divided by the number of distinct genres across the pair. Average over pairs first, then over bundles. |
| Discovery share | Fraction of returned slots occupied by games with fewer than 100 pilot players. |
| Co-play share | Share of bundles with at least one FP-Growth rule between two of their games. |
| Genres per bundle | Distinct genres across the games of a bundle, averaged over bundles. |
| Complete sets | Share of players receiving all three bundles in each of the three styles. |
| All nine combinations | Share receiving every style and price tier combination in the default scenario. |
| Budget compliance | Share of generated bundles within the explicit price window, inclusive. Read alongside complete sets. |
| Repeated slots | Extra occurrences of a game within a player's model and scenario divided by all returned slots. |
| Owned slots | Count of games from visible libraries appearing in the output. |
| Computation time | Per-account time for genre calculation, scoring and assembly of all three models. Both scenarios include the same shared scoring time. Excludes loading, network, explanations and rendering. |

Bundle hit rate covers a variable number of games, so it cannot be directly compared to Hit@20. Individual styles are built sequentially from a shrinking pool. Style hit counts describe contribution to the final result. They do not measure what a player would buy, and a hidden game may be free or unavailable at the requested price.

## Reproduce

From the repository root, install the full project requirements and use the frozen run folder containing the snapshot, pilot files, interactions, targets and individual evaluation results. No Steam key, Spark training job or serving refit is required.

```bash
python -m steam_2026.benchmark_bundles_2026 data/steam_2026/2026-02faff9dc0d1 app/benchmark_2026.json
python -m pytest -q tests/test_bundle_benchmark_2026.py tests/test_app_comparison.py
```

The [report](../../app/benchmark_2026.json) contains aggregate values only. The dashboard reads this fixed report without fetching any player's Steam library. Regenerate it after a change to ranking, eligibility or bundle construction. Timings depend on hardware and system load.
