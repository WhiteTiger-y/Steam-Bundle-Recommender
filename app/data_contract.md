# Data contract: tables the web app reads

The web app (`app/`) reads exported Parquet tables only. It never runs Spark or
opens a cleaning run folder. This page describes those tables for whoever
writes them: the export job (`app/export.py`, see [Exporting a run](#exporting-a-run))
and the models that produce recommendations, bundles and metrics.

The code version of this page is `app/contract.py`. That file decides what
passes, and `tests/test_app_contract.py` checks that every table and column is
named here. A table-format change needs a heads-up in the daily sync, then an
update to both files.

## Files

- One folder, one file per table: `<folder>/<table>.parquet`, for example
  `player_profile.parquet`.
- The app reads `app/mock_data/` by default. Set `STEAM_APP_DATA_DIR` to use
  another folder, such as the export of the frozen run. A relative path starts
  at the repository root.
- The column list of every table is **closed**: an extra column fails
  validation. This stops raw usernames and review text from reaching the demo
  by accident.
- Types are Arrow/Parquet types: `string`, `int64`, `float64`, `bool`,
  `list<string>`. Cast before writing; `app.contract.arrow_schema(name)` gives
  the exact schema. Spark's `long` is `int64` and `double` is `float64`. Spark's
  `int` (int32) does not pass.
- A missing value is null, never NaN.

Check a folder before handing it over:

```sh
python -m app.contract data/app_export
```

## Exporting a run

`app/export.py` turns one finished pipeline run into the app's tables. It needs
only pandas and pyarrow, with no Spark or Java, so anyone with a copy of the
run folder can run it.

1. Copy the finished run folder (`<output_dir>/<run_id>/`, by default under
   `data/raw/cleaned_data/`) to your machine. It must hold `reports/`, `games/`
   and `features/` (cleaning steps 1-3). `models/` and `evaluation/` are
   optional: Track B's `models/chosen_models.json` and
   `models/recommendations/` fill `models` and `recommendations`, Track A's
   `models/bundles/` fills `bundles`, and the harness results in
   `evaluation/` fill `metrics`.
2. From the repository root:

   ```sh
   python -m app.export path/to/<run_id> --out data/app_export
   ```

   Options: `--players-per-tier N` (default 200) or `--all-players`, `--seed`
   (the same seed picks the same demo players), `--overwrite` to replace an
   earlier export. `python -m app.export --help` lists them.
3. Start the app on the export:

   ```sh
   STEAM_APP_DATA_DIR=data/app_export streamlit run app/Home.py            # bash
   $env:STEAM_APP_DATA_DIR = "data/app_export"; streamlit run app/Home.py  # PowerShell
   ```

What the export does:

- It reads `games/game_groups`, `features/game_popularity`,
  `features/user_tiers`, `features/game_interactions_full`,
  `features/preference_signals`, `features/user_genre_scores`,
  `reports/03_user_cleaning.json` (the run's settings), and when present
  `models/chosen_models.json`, `models/recommendations/`, `models/bundles/`
  and `evaluation/<model>__<split>.json`. It never reads `heldout_targets` or
  review text.
- It keeps up to N random players per tier (by `library_user_tier`) in every
  player table, so the library, profile and genre tables cover the same
  players.
- It hashes usernames with the fixed salt (see below).
- `models` lists the models in `chosen_models.json`, in its order, with their
  labels; the one marked `default` (the blend) is the default.
- `recommendations` keeps those models' lists for the demo players, top 20
  each, and adds `reason_text` (see the table below). A `because_item_id` that
  the player does not own, that has no name, or that belongs to another
  reason is set to null, with a note. A list that recommends an owned game
  fails the export.
- `bundles` keeps Track A's bundles of the demo players (only models in
  `models` when there is one), drops the builder's `anchor_item_id` (the game
  at position 1 is the anchor) and adds `reason_text` from the same templates
  as `recommendations`, with the same `because_item_id` clean-up. A bundle
  with an owned game fails the export. `bundles_summary.json` is not read.
- `metrics` holds the harness results of those models, validation and test.
  Results that the harness marks as not reportable are skipped.
- A run without `chosen_models.json` gets empty `models` and
  `recommendations`, and `metrics` from every result in `evaluation/`; a run
  without `models/recommendations/` gets empty `recommendations`; a run
  without `evaluation/` gets empty `metrics`; a run without `models/bundles/`
  gets empty `bundles`. Each prints a note.
- It validates all tables in memory and writes nothing if one fails.
  It refuses an output folder that holds anything other than app tables.

`data/` is gitignored; do not commit an export.

## Player IDs

The pipeline's `user_id` is the raw Steam username. Every app table instead
holds an anonymized ID: `'u'` plus the first 12 hex digits of
`sha256('<salt>:<raw user_id>')`, for example `u3f9a1c0b2d4e`. Validation
rejects any `user_id` that does not look like this.

- In Python: `app.contract.anonymize_user_id(raw_user_id)`.
- In Spark:
  `F.concat(F.lit('u'), F.substring(F.sha2(F.concat_ws(':', F.lit(salt), 'user_id'), 256), 1, 12))`.
- The salt is fixed (`DEFAULT_USER_ID_SALT` in `app/settings.py`), so every
  export gives a player the same ID. Set `STEAM_APP_USER_ID_SALT` to use another
  salt, and use the same one for every export.

Hashing only stops usernames from being displayed. Anyone who knows the salt
and a username can recompute that player's ID.

## Tables

In every table, `item_id` is the game group ID from `games/game_groups`: the
canonical Steam app ID of a game, with its twins merged into it.

### `player_profile`: one row per player

Source: `features/user_tiers`, plus `features/game_interactions_full` for the
unplayed count. Key: `user_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `user_id` | string | no | Anonymized player ID |
| `user_tier` | string | no | `no_games`, `unplayed_library`, `cold`, `medium`, `warm` (from the whole library) |
| `library_owned_games` | int64 | no | Games owned |
| `library_played_games` | int64 | no | Owned games with playtime above zero |
| `library_unplayed_games` | int64 | no | Owned games with zero playtime (unknown playtime is not counted) |
| `backlog_share` | float64 | yes | `library_unplayed_games / library_owned_games`; null when nothing is owned |
| `eval_group` | string | yes | Training games of a split player, named from `run_settings` (by default `3-9`, `10-19`, `20+`); null when not in the split |

Rules: played plus unplayed is at most owned. `no_games` is exactly an empty
library. `unplayed_library` is exactly a library with nothing played.
`user_tier` follows the tier edges in `run_settings`, and `eval_group` is one
of the groups those settings name.

### `player_library`: one row per (player, owned game)

Source: `features/game_interactions_full`, with `preference_label` joined
from `features/preference_signals`. Key: (`user_id`, `item_id`). The export
limits every player table to the same demo players (see `demo_players_per_tier`
in `run_settings`). Counts must match `player_profile` for every player.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `user_id` | string | no | Anonymized player ID |
| `item_id` | string | no | Game group ID |
| `play_status` | string | no | `played` (minutes > 0), `unplayed` (0), `unknown` (null) |
| `playtime_min` | int64 | yes | Lifetime minutes; null when unknown |
| `preference_label` | string | yes | `like`, `not_like`, `inferred_like`, `unknown`; null for the player's hidden validation and test games, which have no training label |

### `player_genres`: one row per (player, genre)

Source: `features/user_genre_scores`. Key: (`user_id`, `genre`). Every
player with at least one played game in a taste genre has a row for every
genre, so `played_games` can be 0.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `user_id` | string | no | Anonymized player ID |
| `genre` | string | no | Taste genre (from `genres_clean`, without Early Access, Free to Play, Massively Multiplayer) |
| `played_games` | int64 | no | Played games with this genre |
| `exposure_score` | float64 | no | Plays this genre more (+) or less (-) than the average player; clipped to [-1, 1.5] |
| `satisfaction_score` | float64 | yes | Likes this genre's games more (+) or less (-) than the genre's average player; clipped to [-1, 1.5] |

### `games`: one row per game group

Source: `games/game_groups`, plus `features/game_popularity` (training
players, popularity band, anchor flag). Key: `item_id`.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `item_id` | string | no | Game group ID |
| `name` | string | yes | Display name; never null when `can_recommend` |
| `genres_clean` | list<string> | no | Store genres, or genre-named tags when there are none (may be empty) |
| `tags` | list<string> | no | Store tags (may be empty) |
| `list_price` | float64 | yes | 2017-18 list price in USD; 0 when free; null when unknown |
| `can_price` | bool | no | `list_price` is known |
| `is_free` | bool | yes | Store flag; null for games without store metadata |
| `can_recommend` | bool | no | A game, in the snapshot window, with a name |
| `can_bundle` | bool | no | `can_recommend` and `can_price`: may go into a budgeted bundle |
| `train_players` | int64 | no | Players with playtime in training data, as `evaluation/harness.py` counts them |
| `popularity_band` | string | no | `popular`, `mid`, `niche` from `train_players` and the band edges in `run_settings`; `niche` is "little-known" |
| `can_anchor` | bool | no | Popular, `can_bundle` and priced above 0: a bundle's well-known game |

Rules: `can_bundle` is exactly `can_recommend` and `can_price`. `can_anchor` is
exactly popular, `can_bundle` and `list_price` above 0. `popularity_band`
follows the band edges in `run_settings`.

### `models`: the models the app offers

Source: `models/chosen_models.json` (Track B). Key: `model`. One row per
model, in the order of the app's model picker.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `model` | string | no | Model name, as in `recommendations` and `metrics` (the harness name, e.g. `blend_als_pop_K10`) |
| `label` | string | no | Display label, e.g. `Blend (final)` |
| `is_default` | bool | no | The model the app shows first |
| `position` | int64 | no | Picker order, 1..n without gaps |

Rules: exactly one default model; labels and positions are distinct. When
`models` is not empty, every `model` in `recommendations`, `bundles` and
`metrics` is in it. An older export may have an empty `models` table.

### `recommendations`: top-K list per (player, model)

Source: `models/recommendations/` (Track B), via the export. Key: (`user_id`,
`model`, `rank`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `user_id` | string | no | Anonymized player ID |
| `model` | string | no | Model name, as in `models` and `metrics` |
| `rank` | int64 | no | 1 is best; 1..K without gaps (K = 20 in the export) |
| `item_id` | string | no | Game group ID |
| `score` | float64 | yes | Model score; null for models without one (popularity) |
| `reason_type` | string | no | `similar_players`, `genre_match`, `popular`, `hidden_gem` (`models/reasons.py`) |
| `because_item_id` | string | yes | A game the player owns that the pick resembles (the liked training game closest in ALS); only for `similar_players` and `hidden_gem`; null when there is none |
| `reason_text` | string | no | One sentence shown in the app |

`reason_type` means:

- `popular`: a most-played game (popularity lists, and the popularity part of
  the blend);
- `genre_match`: a top game of the player's most-played genre (genre
  popularity);
- `similar_players`: ALS, players with a similar library play it;
- `hidden_gem`: an ALS pick outside the `popular` band.

The export writes `reason_text` from these templates (`X` is the name of
`because_item_id`, the genre is the player's most-played genre as
`evaluation/harness.py` `main_genres` picks it):

| `reason_type` | With `because_item_id` / genre | Without |
|---|---|---|
| `similar_players` | Because you played X | Players with libraries like yours play this |
| `hidden_gem` | A lesser-known game, because you played X | A lesser-known game players like you enjoy |
| `genre_match` | A top game in Strategy, your most-played genre | A top game in your favourite genres |
| `popular` | | One of the most-played games among players in our data |

Coverage: the popularity models and the blend have a list for every player.
The two ALS models have one only for players with at least one liked training
game; for anyone else the app shows the default model's list instead.

Rules: a game appears at most once per list. Every game is in `games` with
`can_recommend`. No player is recommended a game they own. `because_item_id`
is in `games` and in the player's `player_library`.

### `bundles`: one row per bundle game

Source: Track A's bundle builder (`models/07_bundles`, `models/08_bundle_rules`),
`<run>/models/bundles/`, via the export. Key: (`user_id`, `model`,
`bundle_rank`, `position`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `user_id` | string | no | Anonymized player ID |
| `model` | string | no | Model whose candidates fill the bundle, as in `models` |
| `bundle_rank` | int64 | no | 1 is best; 1..n without gaps per (player, model) |
| `position` | int64 | no | Place in the bundle, 1..n (3-5) without gaps; 1 is the anchor |
| `item_id` | string | no | Game group ID |
| `list_price` | float64 | no | The game's `list_price`, as in `games` |
| `reason_type` | string | no | `similar_players`, `popular` or `hidden_gem` (meanings as in `recommendations`) |
| `because_item_id` | string | yes | An owned game the pick resembles; only for `similar_players` and `hidden_gem` |
| `reason_text` | string | no | One sentence shown in the app (same templates as `recommendations`) |
| `list_total` | float64 | no | Sum of the bundle's `list_price` |
| `bundle_price` | float64 | no | `list_total` less the discount, rounded to cents |
| `discount` | float64 | no | Bundle discount as a fraction, e.g. 0.25 |
| `budget_low` | float64 | no | Low end of the player's budget band (the player's own band, even when widened) |
| `budget_high` | float64 | no | High end; at least `budget_low` |
| `budget_source` | string | no | `own_library` (from the paid games the player owns) or `all_players` (too few paid games: the band over every player) |
| `budget_widened` | bool | no | The band was widened to find this bundle |
| `bundle_reason` | string | yes | One sentence on why the games go together (an FP-Growth co-play rule); null when there is none |

`list_total` to `bundle_reason` describe the whole bundle and are the same on
every row of it.

Rules:

- A bundle has 3-5 games; a game appears at most once in a player's bundles
  of one model.
- Every game has `can_bundle`, is not owned by the player, and its
  `list_price` matches `games`. The game at position 1 has `can_anchor`.
- `list_total` is the sum of the bundle's prices, `bundle_price` is at most
  `list_total` and equals `list_total x (1 - discount)`; when
  `budget_widened` is false, `bundle_price` is inside the budget band. These
  money checks allow a cent of rounding.
- `because_item_id` follows the `recommendations` rules: in `games` and owned
  by the player.

### `metrics`: evaluation results

Source: `evaluation/harness.py` results, one row per measurement. Key:
(`run_id`, `model`, `split`, `answer_set`, `eval_group`, `k`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Frozen cleaning run ID |
| `model` | string | no | Model name |
| `params` | string | no | Model parameters as a JSON object (`{}` when none) |
| `split` | string | no | `validation` or `test` |
| `answer_set` | string | no | `all`, `recommendable`, `bundle`, `strong`, `less_popular` (the harness's answer sets) |
| `eval_group` | string | no | The harness's `players` value: `all players` or a group named from `run_settings` |
| `answers` | int64 | no | Hidden games in this answer set and group |
| `k` | int64 | no | List length the metric uses |
| `hit_rate` | float64 | yes | The harness's `hit@K` (equal to recall@K with one hidden game per player); null when `answers` is 0 |
| `ndcg` | float64 | yes | `ndcg@K`; null when `answers` is 0; never above `hit_rate` |
| `catalog_coverage` | float64 | yes | From `beyond_accuracy`; per (model, split, k), repeated across groups and answer sets |
| `popular_share` | float64 | yes | From `beyond_accuracy`: share of recommended games in the `popular` band; as above |
| `mid_share` | float64 | yes | Share in the `mid` band; as above |
| `little_known_share` | float64 | yes | Share in the `niche` band; as above |
| `novelty_bits` | float64 | yes | From `beyond_accuracy`; as above |

Rules: the three band shares are all null or add up to 1. `run_id` is the run
in `run_settings`.

### `run_settings`: the run the tables come from

Source: `reports/03_user_cleaning.json` (the settings the run was computed
with), written by the export. Exactly one row; key: `run_id`. The app takes
its tier descriptions, evaluation-group names and band edges from here, never
from `config/`, so labels always match the exported run.

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Cleaning run ID (the run folder name); `mock-run` for mock data |
| `mode` | string | no | `sample` or `full` pipeline run; `mock` for mock data. The app warns on `sample` |
| `user_tier_low` | int64 | no | `user_tier_edges[0]`: `cold` below this many played games |
| `user_tier_high` | int64 | no | `user_tier_edges[1]`: `warm` from this many played games |
| `min_split_played_games` | int64 | no | Played games a player needs to be in the split; the first group starts at this minus 2 |
| `eval_group_low` | int64 | no | `eval_group_edges[0]` |
| `eval_group_high` | int64 | no | `eval_group_edges[1]` |
| `popularity_band_low` | int64 | no | `popularity_band_edges[0]`: `niche` below this many training players |
| `popularity_band_high` | int64 | no | `popularity_band_edges[1]`: `popular` from this many |
| `demo_players_per_tier` | int64 | yes | Players exported per tier; null when every player was exported |
| `exported_at` | string | no | UTC time of the export, e.g. `2026-12-06T12:00:00Z` |

Rules: each low edge is below its high edge. `eval_group_low` is above
`min_split_played_games - 2`, as in the pipeline. Groups are named
`<min_split_played_games - 2>-<eval_group_low - 1>`,
`<eval_group_low>-<eval_group_high - 1>` and `<eval_group_high>+`
(`app.contract.eval_group_labels`).

## Optional tables

The Insights page reads these. A folder may leave any of them out: exports made
before they existed stay valid, and the page says what is missing. When a file
is there, it is checked like the others. `python -m app.export` writes each one
when the run has its source.

### `player_segments`: one row per player: the group from models/09_player_segments

Source: `<run>/models/segments/players.parquet` (`models/09_player_segments`), demo players only. Key: (`user_id`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `user_id` | string | no | Anonymized player ID (see anonymize_user_id) |
| `segment` | string | no | Group ID, as in segments |

### `segments`: one row per player group, over every player of the run

Source: `<run>/models/segments/profiles.csv`, with player counts from `players.parquet`. `EMPTY` and `UNPLAYED` players were not clustered, so their statistics are null. Key: (`segment`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `segment` | string | no | Group ID: S1, S2, ..., or EMPTY / UNPLAYED |
| `segment_name` | string | no | Readable name |
| `players` | int64 | no | Players in the group (the whole run, not the demo sample) |
| `library_games` | float64 | yes | Median games owned; null for EMPTY and UNPLAYED |
| `hours` | float64 | yes | Median hours played |
| `backlog_share` | float64 | yes | Mean share of owned games never played |
| `top_game_share` | float64 | yes | Mean share of playtime in the most-played game |
| `top_genres` | list<string> | no | Genres this group plays more than the average player, strongest first |

### `co_play_rules`: fP-Growth rules from models/bundle_rules

Source: `<run>/models/bundle_rules/` (FP-Growth, `models/bundle_rules.py`). Key: (`antecedent_item_id`, `consequent_item_id`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `antecedent_item_id` | string | no | Players who play this game  |
| `consequent_item_id` | string | no | ... also play this one |
| `support` | float64 | no | Share of player lists with both games |
| `confidence` | float64 | no | Share of the first game's players who also play the second |
| `lift` | float64 | no | confidence / the second game's share among all players |

### `stage_runtimes`: measured time per pipeline stage (tools/time_stages.py)

Source: `<run>/reports/stage_runtimes.json` (`tools/time_stages.py`). Key: (`stage`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `position` | int64 | no | Pipeline order |
| `stage` | string | no | Source file without .py |
| `seconds` | float64 | no | Wall-clock time, with Spark start-up and writing |
| `mode` | string | no | Pipeline mode |
| `spark_master` | string | no | Spark master, e.g. local[4] |
| `driver_memory` | string | no | Spark driver memory |
| `machine` | string | no | System and core count |
| `timed_run_id` | string | no | The run that was timed; may differ from run_settings.run_id |
| `note` | string | yes | What the time leaves out, if anything |

## Checks across tables

When the tables are checked together (`validate_folder`):

- every `user_id` is in `player_profile`;
- every `item_id` and every `because_item_id` is in `games`;
- every `model` is in `models`, unless `models` is empty;
- recommended games can be recommended; bundled games have `can_bundle`, a
  known price equal to their `list_price`, and the game at position 1 has
  `can_anchor`;
- no recommended or bundled game is in the player's `player_library`, and
  every `because_item_id` is;
- every `segment` in `player_segments` is in `segments`, and every game in
  `co_play_rules` is in `games` (when those tables are there);
- `player_library` counts match `player_profile` for every player it covers;
- tiers, evaluation groups and popularity bands follow `run_settings`, and
  `metrics` comes from the run in `run_settings`.

## Mock data

`python app/make_mock_data.py` writes every table into `app/mock_data/`
from a fixed seed: 200 made-up players and 300 made-up games, with the five
models and labels of `chosen_models.json` (the blend is the default) and
metrics for validation and test. As with the real models, players without a
liked game have no ALS lists. Bundles follow Track A's rules in short (a popular
anchor plus lesser-known games, the budget from the player's paid games, a 25%
discount, widening when nothing fits): ALS + gem boost bundles for players with
an ALS list, `global_popularity` bundles for every player who can get one, and
a made-up co-play sentence on about 40% of them. Its `run_settings` has
mode `mock` and popularity band edges 5 and 25 (scaled to 200 players). The files are committed so
the app runs right after a clone. A test fails if they no longer match the
generator; rerun the script after changing it.

## Open items

- The genre-score range follows the default `genre_score_clip` in
  `config/local.example.json`. The export refuses a run with another clip
  until `GENRE_SCORE_RANGE` in `app/contract.py` is updated.
