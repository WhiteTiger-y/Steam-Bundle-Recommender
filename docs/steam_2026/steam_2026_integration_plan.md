# Steam 2026 Live Recommendation Plan

**Proposed scope · December 12, 2026 · Presentation on December 15**

## Goal

A player pastes a public Steam profile link into **Library** and gets recommendations based on their current play history, including games released after 2016. Keep the frozen 2016 demo players, model comparison, and graded test results unchanged.

The [FronkonGames catalog](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) supplies game metadata. The [Steam library fetch](../../steam_2026/fetch_steam_libraries.py) supplies individual play histories. ALS needs both a trained factor for a game and evidence that the player played it to use that game for personalization. A catalog match alone does not guarantee an ALS match.

## Starting point

Local snapshot on December 12, before catalog filtering and duplicate-edition checks.

| Measure | Count |
| --- | ---: |
| Accounts processed | 29,274 |
| Successful library fetches | 7,981 |
| Private responses / request errors | 21,291 / 2 |
| Players with at least one played game | 7,122 |
| Players with at least five played games | 7,031 |
| Distinct player–game pairs with positive playtime | 1,460,829 |
| Distinct played AppIDs | 30,515 |
| AppIDs played by at least five players | 15,951 |

The current snapshot is enough to start a pilot. Measure coverage again after joining the catalog. Public libraries are a selected sample, so report results for this cohort only.

## Schedule and ownership

| Target date | Owner | Deliverable |
| --- | --- | --- |
| Dec 12 | A · Data | Freeze the input snapshot, build the catalog, and report join coverage. |
| Dec 12 | B · Models | Define the evaluation split, train a popularity baseline and pilot ALS, and agree on the export format with C. |
| Dec 12 | C · Frontend | Prepare version-aware loading and account tests using a small fixture. |
| Dec 13 | A + B | Produce the validated 2026 model package and check recommendations and bundles. |
| Dec 13 | C + team | Test public accounts end to end and decide which features are ready to show. |
| Dec 14 | Team | Rehearse the selected demo and prepare an offline backup. |
| Dec 15 | Team | Present the 2016 evaluation and label the 2026 extension separately. |

## Track A · Catalog and player data

- [ ] Pin the catalog revision and record the library snapshot date, input hashes, and a unique 2026 run ID. Keep later fetches separate from this run.
- [ ] Build `steam_2026/catalog_2026.py`. Map AppID, name, release date, price, genres, tags, and header image into a consistent schema. Normalize IDs as strings and preserve missing prices separately from free games.
- [ ] Verify product type and release status. Exclude DLC, tools, soundtracks, unreleased products, and unresolved items from recommendations. A DLC count cannot identify the product type.
- [ ] Deduplicate player–game pairs and retain all owned IDs, including unplayed games, for exclusion. Use positive playtime for training.
- [ ] Report catalog matches, unmatched IDs, eligible games, and post-2016 coverage. Verify currency and discount semantics before using prices in bundles.

**Handoff to B** — Save the normalized catalog, ownership and playtime records, and coverage report under `data/steam_2026/<run_id>/`.

## Track B · Training, evaluation, and bundles

- [ ] Extend [als_2026.py](../../steam_2026/als_2026.py) to read the frozen inputs. Use the same log-hours transformation for training and live account scoring.
- [ ] Split eligible players' played games into training, validation, and test sets before computing popularity, candidate thresholds, or co-play rules. Keep a separate group of unseen players to test live fold-in.
- [ ] Compare popularity and ALS on identical held-out games. Report Hit Rate@20, NDCG@20, catalog coverage, and the share of accounts with usable ALS history. Break out post-2016 results and state the denominators.
- [ ] Choose minimum player counts, popularity bands, gem boost, and blend weights on validation data. Score the final configuration once on the 2026 test set. Keep these results separate from 2016.
- [ ] Build bundles of 3–5 unowned, eligible games with known prices. Check the anchor, estimated budget, and any budget widening. Label a historical discount as simulated.
- [ ] Mine 2026 FP-Growth rules for explanations when time permits. Omit unsupported explanations. Never attach 2016 co-play claims to a 2026 bundle.

**Handoff to C** — Publish the following proposed package in `data/app_live_2026/` only after validating the files together. Keep the existing `data/app_live/` intact.

| File | Required contents |
| --- | --- |
| `settings.json` | Dataset version, run ID, catalog revision, rating method, ALS parameters, popularity thresholds, blend settings, and discount source |
| `catalog.parquet` | Steam AppID to canonical game ID mapping |
| `games.parquet` | Game metadata, training counts, popularity bands, price and eligibility flags |
| `item_factors.parquet` | Canonical game IDs and ALS vectors with the configured rank |
| `signals.parquet`, `genres.parquet` | Statistics needed by the live scoring and genre profile code. Define the log-hours schema with C before export. |
| `rules.parquet` | Validated 2026 co-play rules or an empty table with the agreed schema |

## Track C · Steam link integration

The browser flow runs through [live_panel.py](../../app/live_panel.py), [live_model.py](../../app/live_model.py), and [live.py](../../app/live.py). The frontend calls Python functions directly. A command-line model export alone will not update the app.

- [ ] Validate the 2026 package against its own manifest. Preserve the existing 2016 run checks. Keep live game metadata, model labels, and session state separate from the 2016 comparison tables.
- [ ] Select the rating method from the model settings. Remove assumptions that every model uses 2016 preference weights, including the labels shown in Library.
- [ ] Fetch the public library, map AppIDs, retain unknown titles for display, and compute the player's ALS vector from supported played games. Exclude every owned game and known equivalent edition.
- [ ] Show the active model year, owned games matched to the catalog, and played games used by ALS. Explain when popularity takes over. Keep the [existing frontend setup](../frontend.md) available for rehearsal.

## Demo acceptance checklist

| Test case | Expected result |
| --- | --- |
| Public account with only post-2016 games and usable factors | At least one played title contributes to ALS. The page displays personalized results and the 2026 model label. |
| Mixed library | Supported older and newer titles contribute. No owned title appears in recommendations or bundles. |
| Empty library or no usable factors | The app explains the popularity fallback and shows eligible picks when available. |
| Private profile or API failure | The app shows a clear recovery message without attributing a previous player's results to the new account. |
| Budget too low | The page reports no matching bundle or clearly marks a widened estimate. |
| Missing or mismatched 2026 files | The live extension stays unavailable. The 2016 demo and evaluation still work. |

**Release decision** — Show the extension only after a public account demonstrates post-2016 personalization and the ownership checks pass. If bundles are unverified, show individual recommendations only. If the live flow is unreliable, use the frozen 2016 demo and a recorded, verified 2026 example if available.

**Future work** — Add a content-based model using tags and genres for newly released titles that have too few plays to learn reliable ALS factors.
