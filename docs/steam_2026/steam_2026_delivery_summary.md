# Steam Bundle Recommender | 2026 delivery summary

December 12, 2026 · [Feature branch](https://github.com/WhiteTiger-y/Steam-Bundle-Recommender/tree/feature/steam-2026-live) · [Implementation commit 3823aeb](https://github.com/WhiteTiger-y/Steam-Bundle-Recommender/commit/3823aeb)

The 2026 extension lets a player use games released after 2016 to personalize recommendations and bundles. The trained model can recommend **9,995 games**, including **5,793 released after 2016** and **448 released in 2026**. The original demo players and graded Comparison page still use the frozen 2016 results.

**Status** — Training, offline evaluation, and Streamlit integration are complete. The remaining check is to load a public profile through the Steam Web API with a valid key. The implementation is on `feature/steam-2026-live`. It has not been merged into `main`.

## What the team can demonstrate

1. Open **Library → Use a Steam account** and paste a public profile link. The app reports how many owned games matched the catalog and how many played games contributed to personalization.
2. Open **Recommended Games** to compare ranking methods. The app estimates the player's preferences from playtime using the saved game vectors. This works without retraining the model for each account.
3. Open **Bundle Recommendations** to see groups of 3–5 unowned games, estimated budgets, and explanations where the data supports them. The price slider filters existing bundles. A wider budget is flagged.
4. Switch back to a historical player or open **Comparison**. The live account does not enter the graded evaluation.

## What was built

| Component | Delivered work |
| --- | --- |
| [Catalog preparation](../../steam_2026/catalog_2026.py) | Joined the [December 6 FronkonGames catalog](https://huggingface.co/datasets/FronkonGames/steam-games-dataset/blob/3466fde01ee75553ad9cfa3f67a84f3969ae7694/games.csv) to Steam libraries by AppID. Applied product filters, merged reviewed duplicate editions, and kept unplayed purchases for ownership checks. |
| [Model training](../../steam_2026/train_live_2026.py) | Trained Spark implicit ALS with log-transformed playtime. Built separate evaluation and serving models. Mined 4,210 FP-Growth rules to explain pairs of games in bundles. |
| [Evaluation](../../steam_2026/evaluate_live_2026.py) | Compared 36 parameter combinations on 702 validation accounts. Tested the selected settings on another 702 accounts excluded from training. |
| [Model export](../../steam_2026/export_live_2026.py) | Packaged game vectors, catalog metadata, genre statistics, rules, and settings with file checksums. The package contains no player IDs. |
| [Steam account integration](../../app/live.py) | Added 2026 scoring and release years to the existing lookup flow. Separated live results from historical tables and retained popular recommendations for accounts without usable play history. |

The training snapshot came from 7,981 successful library fetches. After mapping and cleaning, 7,122 active players contributed 1,324,179 played player–game pairs. Private libraries were unavailable, so the results describe this sample.

## What the tests showed

For each test account, we hid one played game and used the remaining library to make recommendations. Hit@20 measures how often the hidden game appeared in the first 20 suggestions. NDCG@20 gives more credit for finding it near the top.

| Model | Hit@20 across 702 accounts | Hit@20 on 339 post-2016 targets | NDCG@20 |
| --- | ---: | ---: | ---: |
| Popularity | 17.52% | 11.80% | 0.0882 |
| ALS | 23.79% | 21.24% | 0.0997 |
| ALS with discovery boost | **23.93%** | **22.71%** | 0.0986 |
| Blend | 22.51% | 18.88% | **0.1083** |

Boosted ALS recovered **77 of 339** post-2016 targets, compared with **40** for popularity. Blend achieved the highest overall ranking score. These results measure recovery of played games. Bundle purchases were not observed.

In a separate offline replay, all 50 sampled active libraries received bundles. Across 218 bundles, one needed a wider budget. No recommendation or bundle included an owned game. The [Streamlit integration test](../../tests/test_steam_2026.py) also used a simulated API response with four post-2016 games. All four contributed to the player's profile.

## Run the demo

Use the feature branch and run the commands from the repository root in an activated Python environment. The team needs two local folders, `data/app_export/` for the historical demo and `data/app_live_2026/` for live scoring. Git excludes both folders. Obtain the prepared files or follow the [rebuild instructions](model_training_2016_vs_2026.md#run-the-extension).

Install the project dependencies once with `python -m pip install -r requirements.txt`. Set `STEAM_API_KEY` privately in the same terminal. Then start Streamlit.

**macOS or Linux**

```bash
export STEAM_APP_DATA_DIR=data/app_export
export STEAM_APP_LIVE_DIR=data/app_live_2026
python -m streamlit run app/Home.py --server.address localhost
```

**Windows PowerShell**

```powershell
$env:STEAM_APP_DATA_DIR = "data/app_export"
$env:STEAM_APP_LIVE_DIR = "data/app_live_2026"
python -m streamlit run app/Home.py --server.address localhost
```

Open [localhost:8501](http://localhost:8501). Confirm that the Library panel shows **2026** and use an account with public **Game details**. To complete the online check, confirm that a known post-2016 game appears in the library, that the model uses at least one played title, and that the resulting picks exclude owned games.

## Limits to explain during the presentation

- A game needs at least ten sample players to enter the recommendation pool. Very recent releases may appear in a library before they can be recommended.
- Prices come from a catalog snapshot. The additional 25.03% bundle discount is simulated. Actual Steam offers may differ.
- The two versions use different cohorts and evaluation designs. Compare models within each experiment. See the [2016 vs. 2026 training comparison](model_training_2016_vs_2026.md) for the full methodology.
