# Steam Bundle Recommender

**Project guide · December 12, 2026 · Branch `feature/steam-2026-live`**

We built a recommender that answers two questions for a Steam player. Which games might I enjoy next? Which of those games would make a good bundle within my budget?

The **2016 version** is the graded experiment. It uses a fixed historical dataset to compare ranking methods under the same conditions. The **2026 version** extends the system to public Steam libraries and a newer game catalog. It lets a player change their preferences, compare models, and regenerate bundles during a demo. Both versions use the same Streamlit application.

A player who spent hundreds of hours in *Battlefield 1* illustrates the design problem. That playtime is evidence of engagement, but it cannot tell us whether the player wants another installment. The live app lets them skip titles beginning with `Battlefield`, keep other shooters eligible, favor cooperative games, and set a maximum price. Those choices change what the system recommends without retraining the model.

## Contents

1. [The two versions at a glance](#1-the-two-versions-at-a-glance)
2. [System architecture](#2-system-architecture)
3. [Data collection and cleaning](#3-data-collection-and-cleaning)
4. [Training and ranking](#4-training-and-ranking)
5. [From ranked games to bundles](#5-from-ranked-games-to-bundles)
6. [Evaluation and results](#6-evaluation-and-results)
7. [Application and live requests](#7-application-and-live-requests)
8. [Running and rebuilding the project](#8-running-and-rebuilding-the-project)
9. [Verification and limitations](#9-verification-and-limitations)

## 1. The two versions at a glance

| Decision | 2016 historical experiment | 2026 live extension |
|---|---|---|
| Primary question | Can we recover a hidden game for a player whose other history was visible during training? | Can we recommend games to an account excluded from training? |
| Run ID | `20261205T005712Z_d4e4107d` | `2026-02faff9dc0d1` |
| Player data | UCSD Australian Steam libraries and reviews | Public libraries fetched again from the original cohort |
| Game metadata | Historical Steam metadata with an estimated August 2016 eligibility window | FronkonGames CSV with a December 6, 2026 release cutoff |
| Preprocessing | PySpark notebooks and shared Python rules | Python and Pandas with selected shared rules and reference files |
| Preference signal | Explicit reviews and relative playtime evidence | Log-transformed hours played |
| Training | Spark implicit ALS | Spark implicit ALS with separate evaluation and serving fits |
| Test population | 59,356 players with held-out games | 702 held-out accounts, separate from 702 validation accounts |
| Default individual ranking | Blend | Blend |
| Default bundle ranking | ALS + gem boost when available | Blend when usable play history is available |
| Bundle options | Up to three bundles per model, with an estimated spending range | Three styles, three price tiers and three to six requested bundles per style |
| App data | Historical export with a sample of players and full-run metrics | Historical export plus a separate package for live inference |

The year labels describe the data and experiment. A player can open a current Steam profile while the app is configured with historical factors, but newer games will contribute only if the selected model recognizes them. The live model label on the Library page identifies the active package.

## 2. System architecture

We separated model training, scoring, and bundle construction so that a change to a price limit does not require a new Spark training job.

```mermaid
flowchart TD
    A[UCSD libraries, reviews and metadata] --> B[Historical cleaning and split]
    B --> C[Baselines, ALS and historical evaluation]
    C --> D[Historical recommendations and bundles]
    D --> E[Parquet app export]
    F[Steam library snapshot and FronkonGames CSV] --> G[2026 catalog and interactions]
    G --> H[Pilot fit and held-out account evaluation]
    G --> I[Serving fit on all active players]
    H --> J[Selected ranking settings]
    I --> K[Live model package]
    J --> K
    L[Public Steam profile] --> M[Steam API and library mapping]
    K --> N[Fold-in and ranking]
    M --> N
    N --> O[Apply preferences and build bundles]
    E --> P[Streamlit application]
    O --> P
```

| Component | Responsibility |
|---|---|
| [Exploratory notebooks](../eda/) | Inspect missing fields, ownership, playtime, popularity, prices and relationships between files. |
| [Historical cleaning](../cleaning/) | Resolve product identities, construct user signals and freeze the evaluation split. |
| [Evaluation harness](../evaluation/harness.py) | Score historical rankings with common metrics and player groups. |
| [Models](../models/) | Train ALS, score candidates, combine rankings, build bundles and generate explanations. |
| [2026 extension](../steam_2026/) | Collect libraries, prepare a newer catalog, evaluate new accounts and export serving artifacts. |
| [App](../app/) | Load validated tables, manage the selected player and render recommendations. |
| [Tests](../tests/) | Check data contracts, model behavior, bundle constraints and user interactions. |

## 3. Data collection and cleaning

### 3.1 What the historical data taught us

Our exploratory analysis found that **36% of owned games had zero playtime** and **19% of users had an empty library**. Counting every purchase as a positive rating would give the model misleading evidence. We therefore use ownership to prevent repeat recommendations and use engagement to estimate preference. The [exploratory findings](../README.md#main-eda-findings) also document how price and popularity relate to playtime.

### 3.2 Historical pipeline

1. [Load sources](../cleaning/01_load_sources.py) reads Steam metadata, Australian user libraries and reviews. The historical bundle file is used later to estimate the discount.
2. [Clean games](../cleaning/02_game_cleaning.py) classifies products, applies reviewed corrections, merges known editions and assigns eligibility flags. A game can be recommendable even when its price is unknown. A priced bundle needs usable prices.
3. [Clean users](../cleaning/03_user_cleaning.py) consolidates player–game interactions, creates the split, and computes preference evidence, genre profiles and popularity bands from training-visible information. Games that are always owned together receive special treatment to avoid revealing a hidden target through another item.

We distinguish explicit likes from inferred engagement. In the historical configuration an explicit like has weight 1.0, strong combined playtime evidence has weight 0.7, and play with little evidence has weight 0.15. An explicit dislike contributes no positive weight. These weights represent confidence in a positive signal.

### 3.3 Live data pipeline

The [library collector](../steam_2026/fetch_steam_libraries.py) revisited Steam accounts from the historical cohort. Of 29,274 attempted accounts, 7,981 returned usable library responses. After catalog mapping, 7,122 players had at least one played game. This is a selected sample of players whose libraries were accessible.

The [2026 catalog builder](../steam_2026/catalog_2026.py) reads the [pinned FronkonGames CSV](https://huggingface.co/datasets/FronkonGames/steam-games-dataset/tree/3466fde01ee75553ad9cfa3f67a84f3969ae7694). It checks AppID uniqueness, parses dates and tags, removes unsuitable products and joins the catalog to library records. It prefers a positive initial price, then falls back to the catalog price. Zero is accepted as free only with supporting free-to-play metadata.

| Snapshot stage | Count | Meaning |
|---|---:|---|
| Source AppIDs | 154,221 | Distinct product identifiers in the pinned CSV |
| Cleaned game groups | 143,482 | Catalog entries retained after filtering and consolidation |
| Raw ownership records | 2,546,258 | Player–AppID records before mapping |
| Mapped ownership records | 2,307,735 | Records matched before equivalent editions were consolidated |
| Positive interactions | 1,324,179 | Consolidated player–game pairs with recorded playtime |
| Games with serving factors | 26,829 | Games represented in the full-data ALS fit |
| Eligible recommendation candidates | 9,995 | Games played by at least ten sampled players |
| Eligible games released after 2016 | 5,793 | Includes 448 titles released in 2026 |

This explains why a catalog with over 140,000 game groups produces roughly 10,000 recommendation candidates. Knowing a title's description and price does not give collaborative filtering enough evidence to rank it.

### 3.4 What we reused

The 2026 preparation stage imports name classification, software genres and DLC rules from [game_rules.py](../cleaning/game_rules.py). It reads the same [manual product corrections](../cleaning/reference/item_role_overrides.csv) and [edition mappings](../cleaning/reference/same_game_app_ids.csv). The mapping table determines which AppIDs may be treated as the same game.

We wrote new ingestion, date parsing, price processing and interaction aggregation for the newer schemas. The [library loader](../steam_2026/als_2026.py) deduplicates player–AppID pairs. The catalog builder maps them to canonical games and sums minutes across equivalent editions. The live pipeline does not execute the three historical cleaning notebooks end to end.

## 4. Training and ranking

### 4.1 From play history to scores

Implicit alternating least squares (ALS) learns one vector per player and one per game. A high dot product means the model associates that game with the player's play patterns. Training alternates between fitting player vectors and game vectors. Unobserved interactions carry less evidence than recorded play.

The Steam library response lacks the historical review signal. For the 2026 model we use `log(1 + minutes_played / 60)` on positive playtime. The logarithm reduces the influence of extremely long sessions. For example, 100 hours receives about 4.62 units of input strength and 10 hours receives about 2.40. The same transformation is used when scoring a newly loaded account.

| Parameter | 2016 | 2026 |
|---|---:|---:|
| Latent dimensions | 64 | 64 |
| Regularization | 0.05 | 0.05 |
| Confidence scaling, alpha | 20 | 10 |
| Iterations / seed | 10 / 42 | 10 / 42 |
| Rating rows used for evaluation fit | 3,055,776 | 1,057,196 |
| Game factors in the deployed model | 9,685 | 26,829 |
| Popularity band boundaries, in players | 100 / 1,000 | 10 / 100 |
| Discovery strength / fade constant | 4 / 100 | 1 / 10 |
| Blend history constant | 10 | 20 |

### 4.2 Five ranking options

| Method | How it ranks games | Role |
|---|---|---|
| Popular | Orders candidates by training player count. | Baseline and fallback for missing history |
| Popular in your genre | Prioritizes popular games in the player's leading genre. | Interpretable preference baseline |
| ALS | Scores games using the learned player and game vectors. | Personalized ranking |
| ALS + discovery | Raises positive ALS scores for less-played games. | Broader exposure to less familiar titles |
| Blend | Combines the discovery ranking and the popularity ranking. | Adaptive default for individual recommendations and 2026 bundles |

The discovery multiplier is `1 + strength × k / (players + k)`. It approaches 1 as a game becomes more popular. A game still needs underlying behavioral evidence to benefit from this adjustment.

Blend uses **rank positions** to put the two sources on comparable scales. Its ALS weight is `n / (n + K)`, with the remaining weight assigned to popularity. In 2026, `n` counts played games with a learned factor and `K = 20`. A player with five recognized games gets 20% ALS weight. A player with 80 gets 80%. The weight describes the ranking contribution, not a guaranteed proportion of games in a bundle.

The live implementation preserves the first 200 Blend results and extends the remaining candidate ranking using the same weights over a larger pool. This gives the bundle builder more options when the user sets a narrow budget. See [ALS utilities](../models/als.py), [live scoring](../app/live.py) and [ranking explanations](../models/reasons.py).


## 5. From ranked games to bundles

The ranking model scores individual games. The bundle builder then chooses a set of games that can be offered together. Separating these decisions lets us compare ranking methods while keeping the shopping constraints consistent.

### Historical bundles

The [historical builder](../models/bundles.py) produces up to three bundles per player and model from popularity or discovery-boosted ALS. Each contains three to five games, starts with a popular paid anchor, and includes lesser-known choices. At most two games may be popular. A lesser-known game moves up 20 places in the candidate list when an FP-Growth rule links it to the anchor, and 20 more when it adds a genre the bundle lacks. Within one model, a game appears in only one bundle for that player.

For players with enough priced games, the builder multiplies the 25th and 75th percentiles of their paid game prices by four to estimate a spending range. It uses a population fallback for sparse libraries and can widen the range when necessary. The historical price slider filters the resulting bundles.

### Live bundles

The [2026 builder](../app/live_bundles.py) offers **Blend**, **ALS + discovery** and **Popular**. Blend is the default when personalized bundles are available. A player without usable history gets Popular bundles. The app replaces the Best Match label with Popular Picks in that case.

The model determines candidate order. The style determines how the system assembles a bundle from those candidates.

| Style | Selection strategy | Preferred size |
|---|---|---:|
| Best Match | Prioritize the highest-ranked eligible games. | 3 games |
| Explore | Favor lesser-known games and downrank the player's leading genre. | 4 games |
| Budget | Give lower-priced titles more weight and try to fit more games into each tier. | 5 games |

The builder tries other sizes between three and five if needed. Budget can include a high-priced bundle because it aims to provide more games at a given spending level.

| Tier | Discounted bundle price | Initial target |
|---|---:|---:|
| Cheap | Below $15 | $10 |
| Medium | $15–$34.99 | $22 |
| High | $35 or more | $45 |

We use a **simulated 25.03% discount** derived from the historical project. The final price is the sum of the catalog prices multiplied by 0.7497 and rounded to cents. A $30.00 list total becomes $22.49, which falls in Medium. Catalog prices may already include sales. These bundles are demonstrations, not purchasable Steam offers.

By default the builder aims for one bundle per tier in each style, giving **nine bundles per selected model**. The sidebar can request three to six per style. The search tries prices near the target first, then the rest of the permitted range. If a player sets a $15–$25 budget, only Medium remains available and the builder looks for multiple distinct bundles within it.

**Hard constraints** include ownership, excluded genres or tags, excluded title prefixes, explicit price bounds, and uniqueness across bundles from the same model. **Soft preferences** include favored genres and tags, the target price within a tier, the preferred bundle size, a co-play rule with the first game, and a genre the bundle does not have yet. A strong interest raises a game's priority without guaranteeing inclusion. If the search cannot assemble enough valid bundles, it returns fewer.

### Explanations

Individual recommendations can point to a related game in the player's library or explain that a game is popular. Blend uses the larger contribution to select the explanation. The [association rule module](../models/bundle_rules.py) uses Spark FP-Growth to identify games frequently played by the same people. The builder uses these rules to favor games that go together, and a matching pair inside a bundle can supply its explanation.

The 2026 run used up to 30 qualifying paid games per player and minimum support of 0.5%, compared with 0.05% historically. It produced 4,210 directed rules. A missing rule leaves the bundle without a co-play explanation. An association does not establish that one game caused someone to play another.

## 6. Evaluation and results

We evaluate whether a hidden played game appears in the top 20 recommendations.

- **Hit@20** is the fraction of players whose hidden game appears anywhere in the first 20 positions.
- **NDCG@20** gives more credit when that game appears near the top. With one relevant target, a hit at rank one scores 1 and a miss scores 0.
- **Catalog coverage** is the share of eligible titles that appear in at least one player's top 20.

### 6.1 Historical test

For eligible players with at least five played games, the historical pipeline reserves one validation game and one test game. The model can learn from remaining visible interactions. Validation supports model selection. The [final test](../models/06_final_test.py) evaluates the chosen models on the locked targets.

| Model | Hit@20 | NDCG@20 | Coverage |
|---|---:|---:|---:|
| Popular | 27.15% | 0.1413 | 1.64% |
| Popular in your genre | 23.66% | 0.1215 | 2.58% |
| ALS | **38.13%** | **0.1901** | 14.34% |
| ALS + gem boost | 35.96% | 0.1784 | **23.26%** |
| Blend | 37.11% | 0.1847 | 22.78% |

Across 59,356 test players, ALS recovered the most hidden games. Blend gave up 1.02 percentage points of Hit@20 relative to ALS while increasing coverage from 14.34% to 22.78%. This trade-off matters for a product intended to expose players to more of the catalog.

### 6.2 New-account test

The [2026 training script](../steam_2026/train_live_2026.py) excludes entire validation and test accounts from the pilot fit. It hides one played game per held-out account and uses the remaining history to estimate that player's vector. This procedure is called **fold-in**. It keeps trained game factors fixed.

The [evaluation script](../steam_2026/evaluate_live_2026.py) searches 36 combinations of minimum player count, discovery strength and Blend history constant. Validation Blend NDCG@20 selects the configuration, with boosted coverage breaking ties. The test uses 702 separate accounts, 8,872 eligible pilot games and 339 hidden targets involving games released after 2016. Ineligible targets count as misses.

| Model | Hit@20 | NDCG@20 | Coverage | Hit@20 on post-2016 targets |
|---|---:|---:|---:|---:|
| Popular | 17.52% | 0.0882 | 1.36% | 11.80% |
| ALS | 23.79% | 0.0997 | 14.78% | 21.24% |
| ALS + discovery | **23.93%** | 0.0986 | **17.30%** | **22.71%** |
| Blend | 22.51% | **0.1083** | 15.67% | 18.88% |

**Why default to Blend?** It achieved the highest 2026 NDCG@20 and automatically changes its reliance on personalization as evidence grows. ALS + discovery recovered more targets overall and was particularly effective for post-2016 releases. The interface keeps it available for direct comparison.

**Compare models within each table.** The player populations, candidate pools and holdout procedures changed. Subtracting the two years' hit rates cannot tell us whether the newer model improved. The 2026 serving model was fitted separately on all active accounts, including the evaluation accounts. Its outputs are excluded from the reported pilot scores.

The scores measure recovery of individual played games. They do not establish that users would buy a bundle or that the nine-bundle layout improves satisfaction.

## 7. Application and live requests

The [Streamlit entry point](../app/Home.py) combines two data sources. The historical export contains nine required Parquet tables and up to four optional ones, described in the [data contract](data_contract.md). The local presentation export contains 1,000 sample profiles, while the comparison metrics come from the full historical experiment. The live model package separately contains game factors, catalog mappings, metadata, genre statistics, rules and a settings manifest.

| Page | What the user can do |
|---|---|
| Library | Select a sample player or load a public Steam account. Inspect ownership, play history and backlog. |
| Store → Featured | Preview the default bundle, individual picks and discovery selections. |
| Store → Recommended Games | Compare the available individual rankings and read game-level reasons. |
| Store → Bundle Recommendations | Switch ranking models, browse styles and set optional preferences in the live sidebar. |
| Comparison | Switch between the 2016 experiment and the 2026 model and [bundle benchmarks](steam_2026/bundle_benchmark_2026.md). Live requests leave these metrics unchanged. |
| Insights | See player groups, games often played together and pipeline run time. Each tab needs its optional table in the export. |
| About | Check the export, run identity and table validation. |

### What happens after a player pastes a Steam link

1. The [account panel](../app/live_panel.py) accepts a profile URL, vanity name or Steam ID. The Python server retrieves the public library using `STEAM_API_KEY`. The player does not enter an API key in the browser.
2. The [live scorer](../app/live.py) maps AppIDs to canonical games and aggregates playtime. Unmatched games remain visible in the library. Only played games with learned factors contribute to fold-in.
3. The scorer estimates a player vector, removes owned and excluded games, computes the rankings, and assembles the bundles. It validates the resulting tables before the pages display them.
4. **Apply preferences** reuses the session library. Exclusions affect both individual recommendations and bundles. Budget limits, preferred tags and bundle counts guide bundle construction. **Reset preferences** restores defaults.

A private game library prevents the lookup. A public library with no recognized played games can still receive popularity-based recommendations. The live session uses a pseudonymous player ID and keeps the loaded library in session memory. The separate offline collection process writes a training snapshot to disk.

## 8. Running and rebuilding the project

### Start with existing artifacts

Run these commands from the repository root in Bash or Zsh. Python 3.11 is a suitable development environment. Install Java 17 for Spark training.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For a quick interface preview, run `python -m streamlit run app/Home.py` with the app directory variables unset. The default mock data contains fictional players and does not enable Steam lookup.

For the full demo, place the historical export in `data/app_export/` and the live model package in `data/app_live_2026/`. The data directories are ignored by Git. Switching branches does not install or replace them. Supply the API key privately through the server environment before starting Streamlit.

```bash
python -m app.contract data/app_export
export STEAM_APP_DATA_DIR=data/app_export
export STEAM_APP_LIVE_DIR=data/app_live_2026
python -m streamlit run app/Home.py --server.address localhost
```

Open [localhost:8501](http://localhost:8501). Check **About → Data check**, then open **Library → Use a Steam account** and confirm the 2026 label. Load a public profile, select Blend, and try a $15–$25 budget. Clear the preferences to restore the three-tier view. See the [frontend guide](frontend.md) for Windows commands and configuration details.

### Rebuild the historical experiment

1. Place `australian_users_items.json`, `australian_user_reviews.json`, `steam_games.json` and `bundle_data.json` in the configured raw directory. Compressed versions are supported.
2. Set the raw directory and run mode in `config/local.json`. Use a fresh run folder to preserve frozen results.
3. Run `cleaning/01–03`, then `evaluation/01`, followed by `models/01–05` in order. These stages construct baselines, train ALS, test fold-in, tune discovery and Blend, and produce recommendation lists.
4. Once model choices are locked, explicitly set `RUN_TEST = True` in the final-test notebook and run `models/06` once. Then run `models/07` and `models/08` for bundles and co-play explanations.
5. Export a complete run using `python -m app.export "$run" --out data/app_export_new`, where `run` points to the historical run folder. Validate that directory with `python -m app.contract data/app_export_new`.

The [repository instructions](../README.md#running-the-pipeline) and [model execution guide](../models/README.md) describe notebook dependencies and output files. Rerunning a historical stage can clear downstream results in the selected run.

### Rebuild the live extension

Use a frozen `data/steam_2026/libraries.jsonl` and the pinned `data/steam_2026/fronkon-3466fde.csv`. Stop collection before preparing the snapshot. Use the run directory printed by the first command if it differs from the recorded example.

```bash
python -m steam_2026.catalog_2026
run=data/steam_2026/2026-02faff9dc0d1
python -m steam_2026.train_live_2026 "$run"
python -m steam_2026.evaluate_live_2026 "$run"
python -m steam_2026.export_live_2026 "$run" data/app_live_2026_new
```

The [exporter](../steam_2026/export_live_2026.py) requires a fresh destination. Check `snapshot.json`, `validation_grid.json` and `results.json` in the run folder. To serve the new package, point `STEAM_APP_LIVE_DIR` at `data/app_live_2026_new` and restart the app. Keep the historical export configured separately.

## 9. Verification and limitations

The latest feature checks covered the live scoring path, bundle constraints, UI behavior and historical compatibility. The following command ran 74 passing tests in the development environment with both local packages present.

```bash
python -m pytest -q tests/test_steam_2026.py tests/test_app_live.py tests/test_app_bundles.py tests/test_app_ui.py
```

The [integration test](../tests/test_steam_2026.py) supplies a simulated Steam response with four post-2016 games and uses the trained package. It checks the default Blend selection, price tiers, exclusions, invalid budgets, empty results, reset behavior and the historical comparison page. It does not require a real API request.

A separate seeded replay of 50 active libraries produced nine bundles per player for each of the three models, or **1,350 bundles**. Every style covered all three tiers under default settings. The checks found no owned games or repeated games within a player's bundles for the same model. Blend and ALS + discovery selected different game sets for all 50 players. This checks implementation behavior on known libraries. It does not prove that players prefer either set.

| Limitation | Implication and next step |
|---|---|
| New games have little interaction history | A title with fewer than ten sampled players is ineligible. A content model using tags or descriptions could retrieve these games. |
| Playtime is an imperfect preference signal | A long session may reflect one favorite title. Collect explicit feedback and evaluate whether it improves later recommendations. |
| Public profiles are a selected sample | The original cohort and privacy settings restrict generalization. Validate on a broader consenting sample. |
| Product classification uses rules | Some editions or non-game products may be misclassified. Review uncertain AppIDs and update the shared reference tables. |
| Bundle search is bounded | A narrow budget can yield fewer results even when other combinations might exist. Measure completion rates across budgets and compare alternative search methods. |
| Catalog prices and factors are snapshots | A live request refreshes the player's library only. Refresh the catalog and retrain to reflect newer releases and interactions. |
| Offline evaluation measures game recovery | Complement the offline bundle benchmark with player ratings, choice tasks and price-sensitivity studies before making claims about purchase intent. |

For the presentation, use the 2016 results to explain controlled model comparison. Then load a public account to demonstrate the 2026 extension, show how the Blend weight changes with recognized history, and apply one exclusion and one price limit. This makes the relationship between the learned ranking and the player's explicit choices visible.
