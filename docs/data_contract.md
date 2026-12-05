# Data contract: tables the web app reads

The web app (`app/`) reads exported Parquet tables only. It never runs Spark or
opens a cleaning run folder. This page describes those tables for whoever
writes them: the Dec 6 export job from the frozen run, and the models that
produce recommendations, bundles and metrics.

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
| `eval_group` | string | yes | `3-9`, `10-19`, `20+` training games; null when not in the split |

Rules: played plus unplayed is at most owned. `no_games` is exactly an empty
library. `unplayed_library` is exactly a library with nothing played.

### `player_library`: one row per (player, owned game)

Source: `features/game_interactions_full`, with `preference_label` joined
from `features/preference_signals`. Key: (`user_id`, `item_id`). The export
may limit this table to the players shown in the demo. Its counts must then
match `player_profile` for those players.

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

Source: `games/game_groups`, plus training popularity as counted by
`evaluation/harness.py`. Key: `item_id`.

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
| `train_players` | int64 | no | Players with playtime in training data. The app's "little-known" label uses the harness threshold (`little_known_max_players`, 100) |

### `recommendations`: top-K list per (player, model)

Source: the models (Track B). Key: (`user_id`, `model`, `rank`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `user_id` | string | no | Anonymized player ID |
| `model` | string | no | Model name, as in `metrics` |
| `rank` | int64 | no | 1 is best; 1..K without gaps |
| `item_id` | string | no | Game group ID |
| `score` | float64 | yes | Model score; null for models without one (popularity) |
| `reason_type` | string | no | `similar_players`, `genre_match`, `popular`, `hidden_gem` (**placeholder values, to agree with Track B**) |
| `reason_text` | string | no | One sentence shown in the app |

Rules: a game appears at most once per list. Every game is in `games` with
`can_recommend`. No player is recommended a game they own.

### `bundles`: bundles per (player, model)

Source: the bundle builder. Key: (`user_id`, `model`, `bundle_rank`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `user_id` | string | no | Anonymized player ID |
| `model` | string | no | Model whose recommendations fill the bundle |
| `bundle_rank` | int64 | no | 1 is best; 1..n without gaps per (player, model) |
| `item_ids` | list<string> | no | 3-5 distinct games |
| `list_total` | float64 | no | Sum of the games' `list_price` |
| `bundle_price` | float64 | no | Price of the bundle; at most `list_total` |
| `budget_low` | float64 | no | Low end of the budget band the bundle was built for |
| `budget_high` | float64 | no | High end; at least `budget_low` |
| `reasons` | list<string> | no | One reason per game, in `item_ids` order |

Rules: every game is recommendable, has a known price, and is not owned by the
player. `list_total` matches the sum of prices to the cent.

### `metrics`: evaluation results

Source: `evaluation/harness.py` results, one row per measurement. Key:
(`run_id`, `model`, `split`, `answer_set`, `eval_group`, `k`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `run_id` | string | no | Frozen cleaning run ID |
| `model` | string | no | Model name |
| `params` | string | no | Model parameters as a JSON object (`{}` when none) |
| `split` | string | no | `validation` or `test` |
| `answer_set` | string | no | `all`, `recommendable`, `strong` |
| `eval_group` | string | no | The harness's `players` value: `all players`, `3-9`, `10-19`, `20+` |
| `answers` | int64 | no | Hidden games in this answer set and group |
| `k` | int64 | no | List length the metric uses |
| `hit_rate` | float64 | yes | The harness's `hit@K` (equal to recall@K with one hidden game per player); null when `answers` is 0 |
| `ndcg` | float64 | yes | `ndcg@K`; null when `answers` is 0; never above `hit_rate` |
| `catalog_coverage` | float64 | yes | From `beyond_accuracy`; per (model, split, k), repeated across groups and answer sets |
| `little_known_share` | float64 | yes | From `beyond_accuracy`; as above |
| `novelty_bits` | float64 | yes | From `beyond_accuracy`; as above |

## Checks across tables

When the tables are checked together (`validate_folder`):

- every `user_id` is in `player_profile`;
- every `item_id`, including those inside `item_ids`, is in `games`;
- recommended and bundled games can be recommended, and bundled games have a
  known price;
- no recommended or bundled game is in the player's `player_library`;
- `player_library` counts match `player_profile` for every player it covers.

## Mock data

`python app/make_mock_data.py` writes all seven tables into `app/mock_data/`
from a fixed seed: 200 made-up players and 300 made-up games, with three
models (`popularity`, `genre_popularity`, `hybrid`). The files are committed so
the app runs right after a clone. A test fails if they no longer match the
generator; rerun the script after changing it.

## Open items

- `reason_type` values are placeholders until Track B agrees on them.
- Allowed `eval_group` values and the genre-score range follow the defaults in
  `config/local.example.json`. If the frozen run changes `eval_group_edges` or
  `genre_score_clip`, update `app/contract.py`.
