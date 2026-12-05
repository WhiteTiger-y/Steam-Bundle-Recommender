# Steam Bundle Recommender

A bundle recommender for Steam players, built on the UCSD Steam data with
PySpark. The pipeline runs top to bottom through these folders:

1. **Cleaning pipeline** (`cleaning/`): three notebooks run in order. Game
   cleaning and user cleaning are separate steps.
2. **Evaluation harness** (`evaluation/`): one way to score every recommender
   on the frozen split, with popularity baselines.
3. **Models** (`models/`): ALS, the content model and their blend.
4. **Bundles** (`bundles/`): co-ownership rules and 3-5 game bundles.
5. **Web app** (`app/`): the demo, reading exported tables.
6. **Exploratory analysis** (`notebooks/`): what is in each file and how the
   files relate.

`models/`, `bundles/` and `app/` hold a README with their planned files until
the code lands.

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
models/                       ALS, content model, blend (Track B)
bundles/                      co-ownership rules, bundle assembly
app/                          web app and its data export (Track C)
notebooks/
├── eda/                      one notebook per raw data file
└── relations_of_data/        how the files relate (one row per game)
config/local.example.json     every setting; copy to config/local.json to override
tests/                        pytest, one file per step
tools/                        build notebooks from their .py sources; execute them
docs/                         design notes and plans (Word)
└── presentation/             slides, report and their charts
```

Data stays out of Git, under `data/`:

```
data/
├── raw/                      raw_dir: the original .json.gz files, never edited
│   └── cleaned_data/<run>/   one folder per pipeline run (output_dir by default)
│       ├── staging/ canonical/ games/ features/   cleaning outputs
│       ├── evaluation/       harness results
│       ├── models/           model factors and top-K lists
│       └── bundles/          ranked bundles per player
├── cache/                    EDA caches
└── app/                      tables exported for the web app
```

## Running the pipeline

1. Put `australian_users_items.json(.gz)`, `australian_user_reviews.json(.gz)`
   and `steam_games.json(.gz)` in the folder named by `raw_dir`.
2. `pip install -r requirements.txt` (Python 3.10+, Java 17 for Spark).
3. Create `config/local.json` with your overrides, for example
   `{"raw_dir": "data", "mode": "full"}`. The example config runs a quick
   sample of 200 players.
4. Run `cleaning/01`, `02`, `03`, then `evaluation/01`. Each run writes to a new
   timestamped folder under `<raw_dir>/cleaned_data/`; steps 2 and 3 continue
   the newest run (or the one named by `run_id`). Re-running a step clears its
   own outputs and everything after it.

From the command line: `python tools/validate_notebook.py` executes all
notebooks in order; `python -m pytest tests` runs the tests. The `.ipynb` files
are generated from the `.py` files next to them with
`python tools/build_notebook.py`; edit the `.py` files.

### What each step decides

| Step | Main rules |
|---|---|
| Game cleaning | A role per item (game, test/beta, tool, software, DLC, media) with `role_confidence` and `needs_review`, corrected by app ID in `cleaning/reference/item_role_overrides.csv`; app IDs merged into one game only when listed in the reviewed `cleaning/reference/same_game_app_ids.csv`; different games always owned together share a `co_owned_set_id`; only games in the (estimated) August 2016 snapshot window can be recommended; `list_price` (0 for free games), `can_price` and `can_bundle`; genres fall back to tags |
| User cleaning | Games only, one row per (player, game); one validation and one test game per player with 5+ played games (games in a co-owned set are never hidden); preference labels and 0-1 confidence weights from training data; genre exposure and satisfaction scores; `train_user_tier`, `library_user_tier`, `has_personal_percentile` and `eval_group`; an answer key with `can_recommend`, `can_bundle` and `strong_target` |
| Evaluation | Hit rate and NDCG at 10/20/50 on all, recommendable, priced (bundle) and strong hidden games, by player group (3-9, 10-19, 20+ training games); coverage, little-known share, novelty |

In `features/`, `item_id` is the game group ID: the canonical Steam app ID of
a game, with its twins merged into it. Models must read only
`features/train_visible_*`, `preference_signals`, `user_genre_scores` and the
`train_*` columns of `user_tiers` (`library_user_tier` includes hidden games).

## Exploratory analysis

The EDA notebooks answer two questions before any model is built:

1. **What is in each data file?** One notebook per raw file (`notebooks/eda/`).
2. **How do the files relate to each other?** Correlations across files and a
   hidden-gem score (`notebooks/relations_of_data/`).

### Per-file EDA (`notebooks/eda/`)

| Notebook | File | What it shows |
|---|---|---|
| `eda_steam_games` | `steam_games.json.gz` | 32K store products: field completeness, releases per year, prices, genres/tags/specs, review sentiment, Metascore, publishers |
| `eda_bundle_data` | `bundle_data.json.gz` | 615 bundles: size, price, discount, bundle price vs. sum of items, genres inside bundles |
| `eda_australian_users_items` | `australian_users_items.json.gz` | 88K users / 5.15M owned games: library size, share of library played, playtime, most owned and most played games |
| `eda_australian_user_reviews` | `australian_user_reviews.json.gz` | 59K reviews: reviews per user, recommend split, reviews over time, review length, helpfulness |
| `eda_steam_reviews` | `steam_reviews.json.gz` | 7.8M worldwide reviews: time trends, reviewer hours and library size, review length, products, reviewers |

### Relations between files (`notebooks/relations_of_data/`)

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
| `relations_*.pkl` | `relations_of_data` notebooks | seconds when the EDA caches exist |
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
