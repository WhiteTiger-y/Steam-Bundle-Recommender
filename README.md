# Steam Bundle Recommender: Exploratory Data Analysis

This branch (`eda`) holds the exploratory analysis for our Steam bundle
recommender (UCSD Steam data). It answers two questions before any model is
built:

1. **What is in each data file?** One notebook per raw file (`notebooks/eda/`).
2. **How do the files relate to each other?** Correlations across files and a
   hidden-gem score (`notebooks/relations_of_data/`).

The cleaning pipeline (PySpark, train/validation/test split) lives on `main`.

## Contents

```
notebooks/
├── eda/                          one notebook per raw data file
│   ├── steam_eda.py              shared loading, caching and chart helpers
│   ├── eda_steam_games.ipynb
│   ├── eda_bundle_data.ipynb
│   ├── eda_australian_users_items.ipynb
│   ├── eda_australian_user_reviews.ipynb
│   └── eda_steam_reviews.ipynb
└── relations_of_data/            how the files relate (one row per game)
    ├── relations.py              per-game tables, correlation measures, heatmaps
    ├── 01_store_vs_reviews.ipynb
    ├── 02_genres_tags_vs_reviews.ipynb
    ├── 03_genre_pairs.ipynb
    ├── 04_sentiment_vs_price.ipynb
    ├── 05_what_goes_unplayed.ipynb
    └── 06_hidden_gems.ipynb
requirements.txt
```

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

## Main findings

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

## Setup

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

No Spark or Java is needed on this branch.

## Running order and caches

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
  must be rebuilt from training-visible data only (see the pipeline on `main`).
