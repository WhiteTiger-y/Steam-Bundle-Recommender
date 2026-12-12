# 2026 bundle benchmark

Open **Comparison → 2026 · Bundles** in Streamlit. Switch between the default price tiers and a fixed $15–$25 budget after discount. The neighboring **2026 · Models** view shows top-20 recommendations on the same test accounts. The historical tab uses a different experiment.

## Protocol

We replay 702 test accounts excluded from the 2026 pilot fit. The benchmark checks that no held-out account occurs in the pilot ratings. It removes the single test target from each library before computing genre preferences, ownership exclusions and the ALS user vector. The scorer uses the pilot game factors, popularity counts and genre baselines. The selected settings come from validation.

Each account receives up to three bundles per style for each model. Popular, ALS + discovery and Blend use the [same builder as the app](../app/live_bundles.py). The Popular baseline ranks by player count but receives the same genre adjustment for Explore and the same pricing rules. The ALS + discovery option uses unboosted ALS for Best Match and Budget, and boosted ALS for Explore. Blend uses the mixed ranking throughout. There are no manually selected likes or exclusions in this experiment.

The default scenario requests one Cheap, Medium and High option per style. The limited scenario requests three options in each style within the same $15–$25 window. Both use the simulated 25.03% discount. Each model starts with a fresh set of candidates. A game may appear in several models, but only once within a player's results for one model and scenario.

## Recorded results

Run `2026-02faff9dc0d1` includes 7,688 paid candidates. Of 702 hidden targets, 502 were eligible for the paid catalog. The other 200 count as misses in the overall hit rate.

| Budget | Model | Hits | Overall hit rate | Eligible hit rate | Coverage | Diversity | Discovery share |
|---|---|---:|---:|---:|---:|---:|---:|
| Default | Popular | 86 | 12.25% | 17.13% | 2.86% | 73.65% | 50.00% |
| Default | ALS + discovery | 112 | 15.95% | 22.31% | 34.38% | 71.21% | 50.81% |
| Default | Blend | 109 | 15.53% | 21.71% | 30.93% | 71.71% | 50.60% |
| $15–$25 | Popular | 72 | 10.26% | 14.34% | 2.46% | 74.47% | 50.00% |
| $15–$25 | ALS + discovery | 102 | 14.53% | 20.32% | 33.25% | 71.17% | 50.46% |
| $15–$25 | Blend | 105 | 14.96% | 20.92% | 29.94% | 71.78% | 50.40% |

Each model produced 6,318 bundles per scenario. All 37,908 bundles passed the ownership and uniqueness checks. The default scenario covered every style and tier for every account. All 18,954 limited bundles fell within the price window.

ALS + discovery recovered three more targets than Blend under default pricing. Blend recovered three more under the fixed budget. These small differences do not establish a statistically reliable winner. Both personalized methods covered a much larger share of the catalog than Popular.

## Reading the metrics

| Metric | Definition |
|---|---|
| Bundle hit rate | Players whose hidden game occurs in any returned bundle divided by all 702 test players. Missing bundles remain in the denominator. |
| Eligible hit rate | Same hits divided by targets eligible for the paid candidate pool before applying any budget. |
| Catalog coverage | Distinct games returned across players divided by the eligible paid pilot catalog. |
| Genre diversity | For each pair in a bundle, one minus the number of shared genres divided by the number of distinct genres across the pair. Average over pairs first, then over bundles. |
| Discovery share | Fraction of returned slots occupied by games with fewer than 100 pilot players. |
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
python -m extra_data.benchmark_bundles_2026 data/steam_2026/2026-02faff9dc0d1 app/benchmark_2026.json
python -m pytest -q tests/test_bundle_benchmark_2026.py tests/test_app_comparison.py
```

The [report](../app/benchmark_2026.json) contains aggregate values only. The dashboard reads this fixed report without fetching any player's Steam library. Regenerate it after a change to ranking, eligibility or bundle construction. Timings depend on hardware and system load.
