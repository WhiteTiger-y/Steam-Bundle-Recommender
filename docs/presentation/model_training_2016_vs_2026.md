# Steam recommender training | 2016 vs. 2026

**December 12, 2026 · Branch `feature/steam-2026-live`**

The 2016 model remains the graded result. The 2026 extension scores a public Steam library against a newer catalog. Of 9,995 eligible titles in the serving model, 5,793 were released after 2016, including 448 dated 2026.

## What changed

| Decision | 2016 historical model | 2026 live extension |
| --- | --- | --- |
| Run | `20261205T005712Z_d4e4107d` | `2026-02faff9dc0d1` |
| Player data | UCSD Australian libraries and reviews | 7,981 successful Steam library fetches from the original cohort, including 7,122 active players after mapping |
| Catalog | Historical Steam metadata with a 2016 eligibility window | [FronkonGames CSV, pinned revision](https://huggingface.co/datasets/FronkonGames/steam-games-dataset/blob/3466fde01ee75553ad9cfa3f67a84f3969ae7694/games.csv), release cutoff Dec 6, 2026 |
| Positive signal | Preference weights from reviews and relative playtime | log(1 + hours played), applied identically during training and live fold-in |
| Spark implicit ALS | Rank 64, alpha 20, regularization 0.05, 10 iterations, seed 42 | Same rank, regularization, iterations and seed. Alpha 10 on the log-hours scale |
| Rating rows | 3,055,776 | 1,057,196 for evaluation, 1,324,179 for the serving refit |
| Game factors | 9,685 | 26,829 after refitting on all active players |
| Popularity cutoffs | 100 and 1,000 training players | 10 and 100. At least 10 players are required for a recommendation |
| Discovery boost | Strength 4, fade constant 100 | Strength 1, fade constant 10 |
| Blend | History weight n / (n + 10) | n / (n + 20), where n counts played titles with factors |
| Co-play explanations | FP-Growth, minimum support 0.05% | Recomputed on 2026 libraries, minimum support 0.5%, 4,210 directed rules |
| Pricing | Historical list prices | Positive initial price where available, otherwise catalog price, which may include sales. The additional 25.03% bundle discount is simulated |
| Evaluation | One validation and one test game per eligible player, with other history visible during training | Entire accounts held out before fitting. One played game hidden per account, then fold in the remaining history |

### Catalog and sample limits

The pinned CSV has 154,221 distinct AppIDs. The Parquet file at the same revision has 124,146 rows. We used the CSV. The [catalog builder](../../steam_2026/catalog_2026.py) applies release, genre, name, DLC category, and reviewed ID rules. It retains 143,482 game groups. These are heuristic classifications. Product type is not independently verified for every title.

Of 2,546,258 ownership records, 2,307,735 matched before edition merging. There were 673,663 positive interactions with post-2016 games. Only 7,981 of 29,274 attempted accounts returned libraries. Private profiles and the original cohort limit generalization. An account may own a title without playing it. Ownership excludes that title from recommendations but contributes no positive rating.

## Evaluation results

Compare models **within each table**. The cohorts, available games, and amount of history visible during training differ. A change in hit rate between years cannot isolate the effect of model quality.

### Historical test · 59,356 players

From the frozen run's `final_test/final_test.csv`. No historical training or model selection was repeated.

| Model | Hit@20 | NDCG@20 | Catalog coverage |
| --- | ---: | ---: | ---: |
| Popularity | 27.15% | 0.1413 | 1.64% |
| Genre popularity | 23.66% | 0.1215 | 2.58% |
| ALS | 38.13% | 0.1901 | 14.34% |
| Boosted ALS | 35.96% | 0.1784 | 23.26% |
| Blend | 37.11% | 0.1847 | 22.78% |

### New-account test · 702 players

The [training script](../../steam_2026/train_live_2026.py) reserves 702 validation accounts and 702 separate test accounts with at least five played titles. The [evaluation script](../../steam_2026/evaluate_live_2026.py) tries 36 combinations of minimum players (5, 10, 20), boost (1, 2, 4), and blend K (2, 5, 10, 20). It selects by validation Blend NDCG@20, breaking ties by boosted coverage. Validation NDCG@20 was 0.1119.

| Model | Hit@20 | NDCG@20 | Catalog coverage | Hit@20 on post-2016 targets |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 17.52% | 0.0882 | 1.36% | 11.80% |
| ALS | 23.79% | 0.0997 | 14.78% | 21.24% |
| Boosted ALS | 23.93% | 0.0986 | 17.30% | 22.71% |
| Blend | 22.51% | 0.1083 | 15.67% | 18.88% |

All 702 test accounts had usable history. Coverage uses 8,872 eligible pilot candidates. The last column uses the 339 hidden games released after 2016. Ineligible targets count as misses. Boosted ALS recovered 77 of those targets versus 40 for popularity. Blend ranked hits highest by NDCG overall. Its popularity weight can still put older games first for short histories.

These figures measure recovery of played games, not purchase intent. The full-data serving refit includes the held-out accounts and is never used to compute these test metrics.

## Run the extension

Use the repository root, a Python environment with `requirements.txt`, and Java 17 for training. The data folders are ignored by Git. Switching branches does not switch local data. Keep the historical export and the 2026 package in separate directories.

**With the existing local package**, set `STEAM_API_KEY` privately in your shell, then run the following in bash or zsh.

```sh
export STEAM_APP_DATA_DIR=data/app_export
export STEAM_APP_LIVE_DIR=data/app_live_2026
python -m streamlit run app/Home.py --server.address localhost
```

Open **Library → Use a Steam account**. Confirm the 2026 label, paste a public profile link and select **Load library**. Check how many games matched and contributed factors. Switch to Recommended Games or Bundle Recommendations. Comparison always reads the historical export. To restore historical lookup, unset `STEAM_APP_LIVE_DIR` and restart.

**To rebuild**, place the pinned CSV at `data/steam_2026/fronkon-3466fde.csv` and the frozen library snapshot at `data/steam_2026/libraries.jsonl`. Stop collection while preparing the snapshot. Replace the example run ID with the ID printed by the first command if the input hashes differ.

```sh
python -m steam_2026.catalog_2026
run=data/steam_2026/2026-02faff9dc0d1
python -m steam_2026.train_live_2026 "$run"
python -m steam_2026.evaluate_live_2026 "$run"
python -m steam_2026.export_live_2026 "$run" data/app_live_2026
```

Use a fresh output directory for a new package. The [exporter](../../steam_2026/export_live_2026.py) refuses to overwrite an existing one. The snapshot hashes, validation grid, and scores are in `snapshot.json`, `validation_grid.json`, and `results.json` under the run folder. The serving package contains game-level tables and a settings manifest, without player IDs.

## Verification and limits

- A seeded offline replay of 50 active libraries produced 218 bundles across the available strategies. Each had 3–5 distinct games, one needed a wider budget, and no owned game appeared in a recommendation or bundle. Every Blend list contained a post-2016 title. This checks serving behavior on known accounts.
- A [Streamlit integration test](../../tests/test_steam_2026.py) replayed a simulated Steam response with four post-2016 titles against the trained package. All four contributed to fold-in. The original comparison remained isolated.
- No live Steam API key was available during verification. A fresh public account request remains to be confirmed. Very recent games with fewer than ten sample players cannot enter the ranked pool. A content model could address this gap.
