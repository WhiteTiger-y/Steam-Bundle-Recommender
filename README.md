# Steam Bundle Recommender

V1 Steam data cleaning and three-signal preference engineering with PySpark.

Open this folder as a PyCharm project and select `.venv/bin/python` as the
interpreter. Open `notebooks/01_v1_data_cleaning.ipynb` and run cells from top to
bottom. Every important step has English Markdown explanations. The matching
`.py` file is both the readable source and an executable alternative.

## Setup

Use Python 3.10–3.12 and Java 17. Create a virtual environment and install:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --prefix .venv --name steam-bundles --display-name "Steam Bundles (.venv)"
```

Copy `config/local.example.json` to `config/local.json` to override the defaults.
Place the files below in `data/raw/`, or set `raw_dir` to their directory.
Plain and gzip-compressed files are supported:

- `australian_users_items.json` / `.json.gz`
- `australian_user_reviews.json` / `.json.gz`
- `steam_games.json` / `.json.gz`

Java is selected from `java_home`, `JAVA_HOME`, the Python environment, or
`PATH`, in that order. The local configuration is ignored by Git.
`STEAM_RAW_DIR` can also override the input path.

The local configuration supplied on this computer already points to the existing
source folder. Source files are read in place, not copied or changed.

## First run

The local configuration on this computer uses `mode: "full"` to process all
records from the three V1 input files. The portable example uses `mode: "sample"`,
with the first 200 complete library records for a quick integration check.
In sample mode, metadata is scanned in full and V1 reviews are restricted to
the selected library users.

With `output_dir: null`, each run writes to `cleaned_data/<run_id>/` inside the
configured raw data folder. Set `output_dir` to an explicit path to override
this destination. Original files and prior runs are left untouched.

Run the same pipeline without the notebook UI:

```sh
.venv/bin/python notebooks/01_v1_data_cleaning.py
```

## Exploring the raw files

`notebooks/eda/` has one notebook per raw file in `data/`, each charting that
file on its own:

| Notebook | File |
|---|---|
| `eda_steam_games.ipynb` | `steam_games.json.gz` |
| `eda_bundle_data.ipynb` | `bundle_data.json.gz` |
| `eda_australian_users_items.ipynb` | `australian_users_items.json.gz` |
| `eda_australian_user_reviews.ipynb` | `australian_user_reviews.json.gz` |
| `eda_steam_reviews.ipynb` | `steam_reviews.json.gz` |

They need `pandas` and `matplotlib` (in `requirements.txt`) but not Spark or
Java. Shared loading and chart helpers live in `notebooks/eda/steam_eda.py`.
The raw files are read in place. The two large files are scanned once (about
2 minutes for `australian_users_items`, 5 to 10 for `steam_reviews`) and the
reduced tables are cached in `data/cache/`; set `REFRESH_CACHE = True` in the
notebook, or delete the cache file, to rebuild.

## Relations between the files

`notebooks/relations_of_data/` joins the files per game (store data plus
per-game summaries of reviews and ownership) and measures how they relate.
Run them after the EDA notebooks; they reuse the EDA caches (or scan the raw
files themselves if the caches are missing).

| Notebook | Question |
|---|---|
| `01_store_vs_reviews.ipynb` | Which store traits go with more reviews, more hours, etc.? Plus every column against every other |
| `02_genres_tags_vs_reviews.ipynb` | Which genres and tags go with longer or shorter play? |
| `03_genre_pairs.ipynb` | Which genres appear together, and how genres mix inside real bundles |
| `04_sentiment_vs_price.ipynb` | Do pricier games get better review labels? |
| `05_what_goes_unplayed.ipynb` | Which kinds of games our Australian users own but never play |
| `06_hidden_gems.ipynb` | Good games that few of our users own; saves `data/cache/hidden_gems.parquet` (quality score, gem score, `is_gem` per game) for the recommender |

Correlations are Spearman (rank based) on games with at least 30 reviews or
owners, shown raw and with popularity removed (partial correlation). Values
between -0.1 and 0.1 are treated as no relationship.

## Cleaning decisions

- Parse bounded JSON or Python literals using `ast.literal_eval`, never `eval`.
- Preserve source fingerprints, source-line provenance, and rejection reasons.
- Keep original IDs as strings and preserve user-ID case. Numeric Steam app IDs
  are validated before entering the canonical game-key columns.
- Keep zero minutes, unknown minutes, and invalid minutes distinct.
- Do not sum duplicate playtime. Conflicting valid values become unknown cleaned
  playtime and are flagged; source observations remain in staging.
- Review votes are true, false, or unknown. Resolve conflicting votes only with
  complete comparable dates and one unambiguous latest vote.
- Missing metadata/reviews do not delete ownership. Deduplicate right-hand tables
  before joining; assert that joins do not multiply ownership rows.
- Keep empty users, free games, sparse users, extreme libraries, and high playtime.
  Eligibility and anomaly flags are separate from record retention.
- DLC/software eligibility is based on metadata hints and must be audited; it is
  not a guaranteed product classification.

## Signals and preference labels

The notebook creates a frozen historical reconstruction split: one validation and
one test game for users with at least five valid played games. Hidden pairs are
removed from ownership **and reviews** before feature computation.

Signals are computed on training-visible data only:

1. Personal engagement percentile among the user's valid positive playtimes.
2. Game-relative percentile among different positive-play users of the same game.
3. Explicit V1 `recommend` choice.

Equal times receive equal ranks. Defaults require 10 played games per user and 20
positive players per game. With no explicit vote or unresolved review conflict,
either of these rules generates an inferred positive:

- Both engagement percentiles are at least `engagement_percentile_cutoff` (0.60).
- Playtime exceeds `long_playtime_threshold_minutes` (120 minutes) and the
  personal percentile exceeds `engagement_percentile_cutoff`. This rule does
  not require a game-relative score. The duration is a behavioral threshold
  inspired by [Steam's refund policy](https://store.steampowered.com/steam_refunds/),
  not proof of refund eligibility or enjoyment.

The label source distinguishes the rules. When both apply, the two-percentile
rule takes priority so newly covered records can be counted separately.
These parameters are validation hypotheses, not data deletion criteria.

| Label | Meaning |
|---|---|
| `like` | Explicit positive review |
| `not_like` | Explicit negative review |
| `inferred_like` | Either playtime-based rule passes without an explicit vote |
| `unknown` | Insufficient evidence or unresolved conflicting reviews |

Explicit votes take priority over playtime. A zero-minute positive review is kept
and flagged. Low playtime/no review never becomes an explicit negative. The two
playtime signals are correlated and do not establish game completion or enjoyment.

## Outputs

Each run includes:

- `source_manifest.json`: input hashes, source counters, cohort and parameters.
- `staging/`: normalized observations and quarantine provenance in JSON Lines.
- `canonical/`: users, ownership, reviews, game metadata, enrichment and quarantine
  in Parquet. User summaries describe the selected full snapshot.
- `features/`: frozen split assignments, train-visible ownership/reviews,
  engagement scores, preference labels and evidence in Parquet.
- `quality_report.json`: reconciliation checks, availability and label counts.

Use `features/` for evaluated modeling. Do not use full-snapshot user summaries
as training features. Final demonstration ownership exclusion must use every
observed owned game; evaluation exclusion uses only visible ownership.

## Validation and notebook maintenance

```sh
.venv/bin/python -m pytest -q
.venv/bin/python tools/build_notebook.py
```

The `.py` file uses percent-format cells. Edit it and rebuild the notebook to keep
both deliverables synchronized. The builder removes execution guards in notebook
cells so they execute naturally. Rebuilding clears notebook outputs.

Raw data, derived datasets, virtual environments, PyCharm metadata, local paths,
and execution artifacts are ignored by Git. The project has the requested GitHub
repository configured as `origin`; private-repository authentication is needed
before a later fetch or push. This setup does not publish files.
