# Steam Bundle Recommender

A bundle recommender for Steam players, built on the UCSD Steam data with
PySpark. The pipeline runs top to bottom through these folders:

1. **Cleaning pipeline** (`cleaning/`): three notebooks run in order. Game
   cleaning and user cleaning are separate steps.
2. **Evaluation harness** (`evaluation/`): one way to score every recommender
   on the frozen split, with popularity baselines.
3. **Models** (`models/`): ALS, its gem boost and blend, the final test, bundles
   and co-play rules, player groups and list variety (see
   [models/README.md](models/README.md); results are [below](#results)).
4. **Exploratory analysis** (`eda/`): what is in each file and how the
   files relate.
5. **Demo app** (`app/`): a Streamlit app that shows players, their
   recommendations, bundles and the model comparison, from exported Parquet
   tables (see [App](#app)).

## See it

**[The scroll presentation](docs/presentation/web/README.md)** tells the whole project as a game level and ends
in the app. From the repository root, with `requirements.txt` installed:

```sh
python docs/presentation/web/serve.py
```

It opens http://localhost:8600 and starts the app on http://localhost:8501. It runs straight after a checkout;
[the guide](docs/presentation/web/README.md) says what to add for live Steam accounts.

The app can also run online on Streamlit Community Cloud: see [deploy/README.md](deploy/README.md).

## Contents

```
cleaning/
├── common.py                 shared config, Spark session, parsing, run folders
├── game_rules.py             the one rule for "is this item a game?"
├── reference/                reviewed tables: same-game app IDs, role overrides by app ID
├── 01_load_sources.ipynb     raw files -> staging/, canonical/ (no cleaning decisions)
├── 02_game_cleaning.ipynb    canonical/ -> games/      what each item is; one row per game
└── 03_user_cleaning.ipynb    canonical/ + games/ -> features/   split, preferences, genre taste, tiers
evaluation/
├── harness.py                metrics, answer sets, popularity recommenders
└── 01_popularity_baselines.ipynb
models/                       ALS, gem boost, blend, recommendations, bundles, co-play rules, player groups
app/                          demo web app (Streamlit) on exported tables; mock data in app/mock_data/
steam_2026/                   2026 extension: fetch today's libraries, 2026 catalog, train/evaluate/export the live model
deploy/                       app tables and the 2026 model for Streamlit Community Cloud
eda/                          exploratory analysis (not part of the pipeline)
├── raw_files/                one notebook per raw data file
├── relations/                how the files relate (one row per game)
└── archive/                  early v1 notebooks, replaced by cleaning/ (kept for reference)
config/local.example.json     every setting; copy to config/local.json to override
tests/                        pytest, one file per step
tools/                        build notebooks from their .py sources; execute them; time each stage
Dockerfile, docker-compose.yml   run the app or the pipeline in a container
docs/                         project guide, data contract, frontend guide
├── steam_2026/               2026 extension: plan, training, benchmark, delivery summary
├── reports/                  team write-ups (Word)
└── presentation/             slides, speaking script and charts; web/ is the scroll presentation
```

Data stays out of Git, under `data/`:

```
data/
├── *.json.gz                 the original files, never edited (raw_dir: "data")
├── cleaned_data/<run>/       one folder per pipeline run (output_dir by default)
│   ├── staging/ canonical/ games/ features/   cleaning outputs
│   ├── reports/              one report per step
│   ├── evaluation/           harness results, one JSON per model and split
│   └── models/               model factors, top-K lists, bundles, player groups
├── app_export/               tables for the app
├── app_live/                 model files for the live Steam account lookup
└── cache/                    EDA caches
```

This is the layout with `"raw_dir": "data"`, which the team uses. The example
config says `data/raw`; runs then go to `data/raw/cleaned_data/`.

## Running the pipeline

1. Put `australian_users_items.json(.gz)`, `australian_user_reviews.json(.gz)`,
   `steam_games.json(.gz)` and `bundle_data.json(.gz)` in the folder named by
   `raw_dir`. The last one gives `models/07` its bundle discount.
2. `pip install -r requirements.txt` (Python 3.10+, Java 17 for Spark).
3. Create `config/local.json` with your overrides, for example
   `{"raw_dir": "data", "mode": "full"}`. The example config runs a quick
   sample of 200 players.
4. Run the steps below in order. `cleaning/01` starts a new timestamped folder
   under `<raw_dir>/cleaned_data/`; every later step continues the newest run,
   or the one named by `run_id` in the config.

| Step | Writes to `<run>/` |
|---|---|
| `cleaning/01_load_sources` | `staging/`, `canonical/`: the raw files as tables |
| `cleaning/02_game_cleaning` | `games/`: one row per game |
| `cleaning/03_user_cleaning` | `features/`: the split, preferences, genre taste, tiers |
| `evaluation/01_popularity_baselines` | `evaluation/`: scores of the two popularity baselines |
| `models/01_als` | `models/als/`: player and game factors, top lists |
| `models/02_als_cold_start` | `models/als_cold_start/`: how ALS does for new players |
| `models/03_gem_boost` | `models/gem_boost/`, `models/als_gem/`: the lift for lesser-known games |
| `models/04_blend` | `models/blend/`: ALS mixed with popularity |
| `models/05_recommendations` | `models/recommendations/`, `models/chosen_models.json`: top 20 for every player |
| `models/06_final_test` | `models/final_test/`: scores on the locked games. Run it **once**, with `RUN_TEST = True` |
| `models/07_bundles` | `models/bundles/` |
| `models/08_bundle_rules` | `models/bundle_rules/` and the reasons in `models/bundles/`. Always rerun it after 07 |
| `models/09_player_segments` | `models/segments/`: player groups |
| `models/10_beyond_accuracy` | `models/beyond_accuracy/`: variety, reach, a spending what-if |
| `models/11_confidence_intervals` | `models/final_test/`: 95% intervals |

Then build the two folders the app reads:

```sh
python -m app.export data/cleaned_data/<run> --out data/app_export --overwrite
python -m app.live_model data/cleaned_data/<run> --out data/app_live
```

**Before re-running anything:** a cleaning step deletes its own outputs, the
outputs of the cleaning steps after it, and all of `evaluation/`. Set `run_id`
so that you know which run you are changing, or work on a copy of the folder.

From the command line: `python tools/validate_notebook.py` executes the cleaning
and evaluation notebooks in order; `python -m pytest tests` runs the tests. The `.ipynb` files
are generated from the `.py` files next to them with
`python tools/build_notebook.py`; edit the `.py` files.

To time the stages, run `python tools/time_stages.py`: it runs them in a new
run folder and writes `<run>/reports/stage_runtimes.json`, which the app export
picks up for the Insights page.

### With Docker

`docker-compose.yml` runs the app or single pipeline steps with Python and Java
already installed. `data/` is mounted, not copied into the image.

```sh
docker compose up app                                    # mock data, http://localhost:8501
STEAM_APP_DATA_DIR=data/app_export docker compose up app  # the shared export
docker compose run --rm pipeline cleaning/01_load_sources.py
```

The pipeline service reads the raw files from `data/`. For a full run, give
Docker more memory than the `driver_memory` set for Spark in the config. The
containers were tested with mock data and a 200-player sample, not a full run.

### What each step decides

| Step | Main rules |
|---|---|
| Game cleaning | A role per item (game, test/beta, tool, software, DLC, media) with `role_confidence` and `needs_review`, corrected by app ID in `cleaning/reference/item_role_overrides.csv`; app IDs merged into one game only when listed in the reviewed `cleaning/reference/same_game_app_ids.csv`; different games always owned together share a `co_owned_set_id`; only games in the (estimated) August 2016 snapshot window can be recommended; `list_price` (0 for free games), `can_price` and `can_bundle`; genres fall back to tags |
| User cleaning | Games only, one row per (player, game); one validation and one test game per player with 5+ played games (games in a co-owned set are never hidden); preference labels and 0-1 confidence weights from training data; genre exposure and satisfaction scores; a popularity band per game from training players (`popular` / `mid` / `niche`, `popularity_band_edges`) and `can_anchor` (popular, priced, not free); `train_user_tier`, `library_user_tier`, `has_personal_percentile` and `eval_group`; an answer key with `can_recommend`, `can_bundle`, `strong_target` and `popularity_band` |
| Evaluation | Hit rate and NDCG at 10/20/50 on all, recommendable, priced (bundle), strong and less popular (outside the `popular` band) hidden games, by player group (3-9, 10-19, 20+ training games); coverage, share of each popularity band, novelty |

In `features/`, `item_id` is the game group ID: the canonical Steam app ID of
a game, with its twins merged into it. Models must read only
`features/train_visible_*`, `preference_signals`, `user_genre_scores`,
`game_popularity` and the `train_*` columns of `user_tiers` (`library_user_tier` includes hidden games).

## Results

One played game was hidden for each of 59,356 players in the 2016 data. A hit
means it was among the player's 20 recommendations. All choices were made on a
separate validation game; these test games were scored once.

| Model | Hit@20 | 95% interval | NDCG@20 | Games shown to at least one player |
|---|---|---|---|---|
| Popular | 27.2% | 26.8-27.5 | 0.141 | 1.6% |
| Popular in your genre | 23.7% | 23.3-24.0 | 0.122 | 2.6% |
| **ALS** | **38.1%** | 37.7-38.5 | 0.190 | 14.3% |
| ALS + gem boost | 36.0% | 35.6-36.3 | 0.178 | 23.3% |
| Blend (app default) | 37.1% | 36.7-37.5 | 0.185 | 22.8% |

ALS finds the most hidden games. The blend gives up one point to show more of
the catalog and to serve players ALS knows little or nothing about.

Every number and its source file: [Track B numbers](docs/presentation/track_b_numbers.md).
Slides and charts: [docs/presentation/](docs/presentation/). The 2026 model uses
other players and another catalog, so its scores are not comparable with these:
see [2016 vs 2026](docs/steam_2026/model_training_2016_vs_2026.md).

## App

See the [frontend guide](docs/frontend.md) for setup, launch commands, and a walkthrough of the demo.

A Streamlit demo app (`app/`). It reads one folder of exported Parquet tables
and never starts Spark. Without settings it shows the committed mock data
(`app/mock_data/`, made-up players and games), so it runs straight after a
checkout.

### Run it

From the repository root, with Python 3.11 (any 3.10+ works for the app alone;
on Windows the pipeline needs 3.11, because PySpark crashes on 3.12 and 3.13):

```sh
python -m venv .venv
.venv\Scripts\activate            # bash: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/Home.py
```

If PowerShell refuses to run the activate script (execution policy), skip it
and call the venv's Python directly: `.venv\Scripts\python -m pip ...`,
`.venv\Scripts\python -m streamlit run app/Home.py`.

The app opens at http://localhost:8501 and looks like a game store, with a
menu at the top:

- **Store:** *Featured* (start page), *Bundle Recommendations* and
  *Recommended Games* for the chosen player. Featured offers experienced, casual
  and new player examples when available, plus **Random player** and **Choose player**.
  The price slider filters existing bundles and keeps the original budget estimate.
  Discovery picks are games outside the most-played group.
- **Library:** pick a player by tier or ID; their games, backlog and genre taste.
- **Comparison:** what the comparison is for, how the models do on accuracy and
  discovery, and what their bundles contain. It needs no player.
- **Insights:** player groups, games played together and pipeline run time.
  Each tab needs its optional table in the export and says so when it is missing.
- **About:** the project, and whether the tables pass the data contract.

If the app fails after an update, rerun `pip install -r requirements.txt`: it
needs Streamlit 1.60 or newer. Run it from the repository root, where
`.streamlit/config.toml` sets the colors. Game images load from Steam's public
image server, so they need internet access; without it (and with mock data)
tiles show the game's name.

`requirements.txt` installs everything, PySpark and JupyterLab included, which
takes several minutes. For the app alone, these are enough:

```sh
pip install "numpy>=1.26" "pandas>=2.1,<4" "pyarrow>=15,<25" "streamlit>=1.60,<2" "pytest>=8,<9"
```

### Real data

The export of the frozen run is shared on the team Drive (`app_export.zip`),
never on GitHub. Unzip it to `data/app_export/` (`data/` is ignored by Git),
check it, and point the app at it:

```sh
python -m app.contract data/app_export
$env:STEAM_APP_DATA_DIR = "data/app_export"; streamlit run app/Home.py   # PowerShell
STEAM_APP_DATA_DIR=data/app_export streamlit run app/Home.py             # bash
```

The About page says which folder it reads and whether every table passes the
data contract. Player IDs in the export are salted hashes, not Steam
usernames. `docs/data_contract.md` describes the tables and how to make a new
export from a run folder (`python -m app.export`).

### Try it with a Steam account

**Library > Use a Steam account** reads a public Steam library and works out
recommendations and bundles on the spot, with the same model and bundle rules
as the exported players. It needs the full `requirements.txt`, the real data
above, and two more things:

1. The model files, made once from the same finished run (after
   `models/08_bundle_rules`): `python -m app.live_model <run folder>` writes
   `data/app_live/` (game-level data only, no player IDs).
2. Your own [Steam Web API key](https://steamcommunity.com/dev/apikey) in
   `STEAM_API_KEY`. Never commit it.

```sh
export STEAM_API_KEY="<your key>"      # PowerShell: $env:STEAM_API_KEY = "<your key>"
STEAM_APP_DATA_DIR=data/app_export streamlit run app/Home.py --server.address localhost
```

`--server.address localhost` keeps other computers on the network from using
the app, and your key with it. The account's "Game details" must be Public in
its Steam privacy settings. Use your own account, or one whose owner agreed.
The library stays in the browser session and is not saved. The model knows
games up to 2016; newer games are listed in the library but do not shape the
picks.

### Tests

```sh
python -m pytest tests/test_app_*.py                        # bash
python -m pytest (Get-ChildItem tests/test_app_*.py)        # PowerShell (it does not expand *)
```

They take 5-10 minutes (the page tests start the app in Streamlit's test
runner). `tests/conftest.py` imports PySpark, so run them in an environment
with the full `requirements.txt`, or add `--noconftest` in an app-only
environment (the one test that needs Spark is then skipped). After changing
`app/make_mock_data.py`, run `python app/make_mock_data.py` and commit
`app/mock_data/` with it.

## Exploratory analysis

The EDA notebooks answer two questions before any model is built:

1. **What is in each data file?** One notebook per raw file (`eda/raw_files/`).
2. **How do the files relate to each other?** Correlations across files and a
   hidden-gem score (`eda/relations/`).

### Per-file EDA (`eda/raw_files/`)

| Notebook | File | What it shows |
|---|---|---|
| `eda_steam_games` | `steam_games.json.gz` | 32K store products: field completeness, releases per year, prices, genres/tags/specs, review sentiment, Metascore, publishers |
| `eda_bundle_data` | `bundle_data.json.gz` | 615 bundles: size, price, discount, bundle price vs. sum of items, genres inside bundles |
| `eda_australian_users_items` | `australian_users_items.json.gz` | 88K users / 5.15M owned games: library size, share of library played, playtime, most owned and most played games |
| `eda_australian_user_reviews` | `australian_user_reviews.json.gz` | 59K reviews: reviews per user, recommend split, reviews over time, review length, helpfulness |
| `eda_steam_reviews` | `steam_reviews.json.gz` | 7.8M worldwide reviews: time trends, reviewer hours and library size, review length, products, reviewers |

### Relations between files (`eda/relations/`)

| Notebook | Question |
|---|---|
| `01_store_vs_reviews` | Which store traits (price, age, genres, tags, sentiment, ...) go with how a game is reviewed and played? Also every column against every other. |
| `02_genres_tags_vs_reviews` | Which genres and tags go with longer or shorter play? |
| `03_genre_pairs` | Which genres appear together on a game, and how genres mix inside real bundles |
| `04_sentiment_vs_price` | Do pricier games get better review labels? |
| `05_what_goes_unplayed` | Which kinds of games our Australian users own but never play |
| `06_hidden_gems` | Good games that few of our users own. Saves `data/cache/hidden_gems.parquet` with a quality score, gem score and `is_gem` flag per game. |

Correlations are Spearman (rank based), shown both raw and with popularity
removed (partial correlation). Values between -0.1 and 0.1 are treated as no
relationship.

## Main EDA findings

- **Ownership is not play.** 36% of owned games have zero playtime and 19% of
  users have an empty library. A typical game is owned but never started by
  about 45% of its owners.
- **Price goes with engagement.** Pricier games are played longer (Spearman
  0.53) and are left unplayed far less (12% of owners for $30+ games vs. about
  47% under $15). Price is *not* a quality signal: it barely relates to review
  sentiment (Cramér's V 0.10).
- **Popularity drives much of everything.** The number of tags mostly reflects
  popularity, and little-known games are the ones most often left unplayed.
- **Explicit votes are scarce and positive.** 88.5% of Australian reviews
  recommend the game, and `steam_reviews` has no recommend flag at all.
- **Hidden gems exist.** Quality and popularity are only weakly related (no
  correlation above 0.34). Notebook 06 finds 338 gems, which are played far
  more than other little-owned games (19% vs. 50% of owners never start them).
- **Bundles are mixed.** Only part of `bundle_data` is pure game bundles; many
  are game + DLC packs, soundtrack editions or video episodes.

## EDA setup

1. Put the five raw files in `data/` (the folder is ignored by Git):
   `steam_games.json.gz`, `bundle_data.json.gz`,
   `australian_users_items.json.gz`, `australian_user_reviews.json.gz`,
   `steam_reviews.json.gz`
   ([UCSD Steam data](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data)).
2. Create an environment (Python 3.10+) and install:

   ```sh
   pip install -r requirements.txt
   ```

3. Open a notebook from its own folder and run all cells.

The EDA notebooks need no Spark or Java.

## EDA running order and caches

Raw files are read in place and never modified. Slow scans are cached in
`data/cache/`:

| Cache | Built by | First run |
|---|---|---|
| `steam_reviews_full.pkl` | `eda_steam_reviews` | 5-10 minutes (1.3 GB file) |
| `australian_users_items.pkl` | `eda_australian_users_items` | about 2 minutes |
| `game_names.pkl` | the review notebooks | seconds |
| `relations_*.pkl` | `eda/relations` notebooks | seconds when the EDA caches exist |
| `hidden_gems.parquet` | `06_hidden_gems` | seconds |

Run the EDA notebooks first; the relations notebooks reuse their caches (and
scan the raw files themselves if the caches are missing). Set
`REFRESH_CACHE = True` in a notebook, or delete the cache file, to rebuild.

## Notes and limits

- Store prices are list prices from around 2017-18, not what players paid.
- The Australian ownership snapshot dates from about August 2016; games
  released later look "unowned" rather than unpopular (handled in notebook 06).
- `steam_reviews` comes from Steam users worldwide, not from our Australian
  users.
- These notebooks describe the **full snapshot**. Features for evaluated models
  come from training-visible data only (`cleaning/03_user_cleaning`).
- The EDA notebooks still use their own copy of the game rules; switching them
  to `cleaning/game_rules.py` and the pipeline tables is a pending task.
