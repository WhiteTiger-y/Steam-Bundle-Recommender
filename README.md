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

Copy `config/local.example.json` to `config/local.json`. Set `raw_dir` to the
directory containing these files, either plain or gzip-compressed:

- `australian_users_items.json` / `.json.gz`
- `australian_user_reviews.json` / `.json.gz`
- `steam_games.json` / `.json.gz`

Set `java_home` if Java 17 is not already selected in the environment. The local
configuration is ignored by Git. `STEAM_RAW_DIR` can also override the input path.

The local configuration supplied on this computer already points to the existing
source folder. Source files are read in place, not copied or changed.

## First run

The default is `mode: "sample"`, with 200 complete library records. It is a prefix
sample for checking integration, not a representative sample for research.
Metadata is scanned in full; V1 reviews are scanned and restricted to the selected
library users. This preserves whole per-record libraries, including unplayed games.

For all library records, change `mode` to `"full"`. An output run has a unique
directory under `data/runs/`; previous runs are not overwritten. Full-data execution
has not been assumed to pass merely because a sample passes.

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
positive players per game. A percentile of at least 0.60 on **both** qualified
signals generates an inferred positive when no explicit vote is available.
These parameters are validation hypotheses, not data deletion criteria.

| Label | Meaning |
|---|---|
| `like` | Explicit positive review |
| `not_like` | Explicit negative review |
| `inferred_like` | Both qualified engagement signals meet the cutoff |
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
