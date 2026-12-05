# %% [markdown]
# # Step 3 of 3: User cleaning and preference signals
#
# Builds everything about players from **games only** (step 2), with one row
# per (player, game group):
#
# 1. Library and reviews at game level; a frozen train / validation / test split.
# 2. Preference evidence **from training-visible information only**: explicit
#    review votes, engagement relative to other players of the same game, and
#    engagement relative to the player's own library after adjusting for each
#    game's typical playtime. The playtime signals are related views of the
#    same behaviour, not independent evidence.
# 3. Per owned game: a readable label (`like`, `not_like`, `inferred_like`,
#    `unknown`) and a confidence weight between 0 and 1. Only an explicit
#    negative review is a negative; low playtime, no review and owned but
#    unplayed never are. No field establishes game completion.
# 4. Per player: exposure and satisfaction scores per genre, and a tier by how
#    much history they have.
# 5. Per game: a popularity band (popular / mid / niche) from training players,
#    and whether it can anchor a bundle.
# 6. An answer key for the hidden validation and test games.
#
# In `features/`, `item_id` is the **game group ID** from step 2: the canonical
# Steam app ID of the game, with its twins merged into it.

# %% [markdown]
# ## 1. Continue the newest run

# %%
import json
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'config/local.example.json').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pyspark.sql import Window, functions as F

from cleaning.common import (assert_unique, bool_any, checkpoint, counts_by, find_run, load_config,
                             prepare_step, read_report, start_spark, write_report)

STEP = '03_user_cleaning'
EMPTY = lambda: F.array().cast('array<string>')  # an empty string array (needs a Spark session)

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='02_game_cleaning')
    prepare_step(run_dir, STEP)
    feature_dir = run_dir / 'features'
    print('Run:', run_id)
    spark = start_spark(config, 'Steam03UserCleaning')
    read = lambda path: spark.read.parquet(str(run_dir / path))
    interactions, users, review_records = read('canonical/interactions'), read('canonical/users'), read('canonical/review_records')
    catalog, groups = read('games/item_catalog'), read('games/game_groups')

# %% [markdown]
# ## 2. Libraries and reviews at game level
#
# Only items whose role is `game` are used; test servers, SDKs, DLC, software
# and videos stay in `canonical/` but are not player evidence. App IDs of one
# game group are combined per player:
#
# - Minutes are **summed** over the member apps (single player plus
#   multiplayer is time on the same game). Unknown minutes are ignored when
#   another member is known (`playtime_partial`); all unknown stays null.
# - Reviews of any member count for the group. Conflicts are resolved as
#   before: exact duplicates are removed; differing votes are resolved only when
#   every record has a complete date and the latest date has one known vote.
#   Otherwise `review_conflict` is true and the vote stays unknown. Missing or
#   invalid votes never become negative votes.
#
# Both tables are **full snapshot** (they include the hidden games) and exist
# for the split and the answer key; models must read `train_visible_*`.

# %%
def game_interactions(interactions, catalog, groups):
    mapped = interactions.join(catalog.filter('is_game').select('item_id', 'game_group_id'), 'item_id')
    merged = mapped.groupBy('user_id', 'game_group_id').agg(
        F.count('*').alias('source_item_count'),
        F.sum('playtime_min').alias('playtime_min'),
        F.count('playtime_min').alias('_known'),
        F.sum('recent_min').alias('recent_min'),
        bool_any('playtime_conflict').alias('playtime_conflict'),
        bool_any('high_playtime_flag').alias('high_playtime_flag'),
        bool_any('recent_exceeds_lifetime').alias('recent_exceeds_lifetime'))
    meta = groups.select('game_group_id', 'name', F.col('genres_clean').alias('genres'), 'tags', 'can_recommend',
                         'can_bundle', 'metadata_available', 'co_owned_set_id')
    return (merged.join(meta, 'game_group_id').withColumnRenamed('game_group_id', 'item_id')
            .withColumn('playtime_partial', (F.col('_known') > 0) & (F.col('_known') < F.col('source_item_count')))
            .withColumn('play_status', F.when(F.col('playtime_min').isNull(), 'unknown')
                        .when(F.col('playtime_min') == 0, 'unplayed').otherwise('played'))
            .drop('_known'))


def game_review_records(review_records, catalog):
    groups = catalog.filter('is_game').select('item_id', 'game_group_id')
    return (review_records.join(groups, 'item_id').withColumn('item_id', F.col('game_group_id'))
            .drop('game_group_id'))


def clean_reviews(df):
    payload = [c for c in df.columns if c != 'source_line']
    unique = df.dropDuplicates(payload)
    grouped = unique.groupBy('user_id', 'item_id').agg(
        F.count('*').alias('review_record_count'),
        F.collect_set('review_recommend').alias('_states'),
        F.max('effective_date').alias('_max_date'),
        (F.count('effective_date') == F.count('*')).alias('_all_dated'),
        F.max(F.col('recommend_invalid').cast('int')).cast('boolean').alias('recommend_invalid_present'),
        F.max(F.col('date_incomplete').cast('int')).cast('boolean').alias('date_incomplete_present'),
    )
    latest = (unique.join(grouped.select('user_id', 'item_id', '_max_date'), ['user_id', 'item_id'])
              .groupBy('user_id', 'item_id').agg(
                  F.collect_set(F.when(F.col('effective_date') == F.col('_max_date'), F.col('review_recommend'))).alias('_latest_states')))
    result = grouped.join(latest, ['user_id', 'item_id'])
    result = result.withColumn('review_recommend',
        F.when(F.size('_states') == 1, F.element_at('_states', 1))
         .when(F.col('_all_dated') & (F.size('_latest_states') == 1), F.element_at('_latest_states', 1)))
    return (result.withColumn('review_changed', F.size('_states') > 1)
            .withColumn('review_conflict', (F.size('_states') > 1) & F.col('review_recommend').isNull())
            .withColumn('has_review', F.lit(True))
            .drop('_states', '_max_date', '_all_dated', '_latest_states'))

# %%
if __name__ == "__main__":
    enriched = checkpoint(game_interactions(interactions, catalog, groups), feature_dir, 'game_interactions_full')
    reviews = checkpoint(clean_reviews(game_review_records(review_records, catalog)), feature_dir, 'game_reviews_full')
    reviews.groupBy('review_recommend', 'review_conflict').count().show()

# %% [markdown]
# ## 3. Freeze train, validation, and test assignments
#
# Eligible players have at least `min_split_played_games` played games.
# Deterministic hashing picks one validation game and one test game per eligible
# player; all other ownership, including zero and unknown playtime, stays in
# train. Players with conflicting Steam IDs are not eligible.
#
# Games in a co-owned set (step 2: different games always handed out together)
# are never hidden: they all stay in training, on the same side of the split, so
# a hidden game cannot be read off a companion that came in the same package.
# App IDs of one game were already merged, so a hidden game cannot have a copy
# of itself in training either.
#
# This is historical reconstruction, not purchase forecasting.

# %%
def make_split(interactions, users, config):
    visible = interactions.join(users.select('user_id', 'identity_conflict'), 'user_id')
    positive = visible.filter((F.col('playtime_min') > 0) & ~F.col('identity_conflict')
                              & F.col('co_owned_set_id').isNull())
    sizes = positive.groupBy('user_id').count().filter(F.col('count') >= config['min_split_played_games'])
    order = Window.partitionBy('user_id').orderBy(F.sha2(F.to_json(F.struct(
        F.col('user_id'), F.col('item_id'), F.lit(config['split_seed']).alias('seed'))), 256), 'item_id')
    heldout = (positive.join(sizes.select('user_id'), 'user_id').withColumn('_rank', F.row_number().over(order))
               .filter('_rank <= 2').select('user_id', 'item_id',
                    F.when(F.col('_rank') == 1, 'validation').otherwise('test').alias('split')))
    return (interactions.select('user_id', 'item_id').join(heldout, ['user_id', 'item_id'], 'left')
            .fillna('train', subset=['split']).withColumn('split_seed', F.lit(config['split_seed'])))

# %%
if __name__ == "__main__":
    assignments = checkpoint(make_split(enriched, users, config), feature_dir, 'split_assignments')
    hidden = assignments.filter("split != 'train'").select('user_id', 'item_id')
    train = checkpoint(enriched.join(hidden, ['user_id', 'item_id'], 'left_anti'), feature_dir, 'train_visible_interactions')
    train_reviews = checkpoint(reviews.join(hidden, ['user_id', 'item_id'], 'left_anti'), feature_dir, 'train_visible_reviews')
    assignments.groupBy('split').count().show()

# %% [markdown]
# ## 4. Compute engagement signals
#
# Every signal uses only unique, positive, training-visible playtimes.
#
# - **Game-relative percentile** (`game_engagement_percentile`): this player's
#   rank among all positive-play players of the same game. Needs
#   `min_game_players` players.
# - **Typical time of a game** (`game_typical_log_time`): the median of
#   log(1 + minutes) among the game's training players, pulled toward the median
#   over all games with weight `game_typical_shrinkage`.
# - **Relative engagement**: log(1 + minutes) minus the game's typical log time.
# - **User relative percentile** (`user_relative_percentile`): the rank of
#   relative engagement among the player's own played games, pulled toward 0.5
#   with weight `user_percentile_shrinkage`. Needs `min_user_played_games`
#   games. Ranking time relative to each game's typical time removes the bias
#   against short games.
# - `user_engagement_percentile` keeps the raw-time rank for comparison only.
#
# `percent_rank = (rank - 1) / (n - 1)` gives equal values equal scores.

# %%
def engagement_signals(interactions, users, config):
    positive = (interactions.join(users.select('user_id', 'identity_conflict'), 'user_id')
                .filter((F.col('playtime_min') > 0) & ~F.col('identity_conflict'))
                .withColumn('_log_time', F.log1p('playtime_min')))
    overall = positive.agg(F.expr('percentile(_log_time, 0.5)')).first()[0] or 0.0
    shrink = float(config['game_typical_shrinkage'])
    typical = (positive.groupBy('item_id')
               .agg(F.count('*').alias('_n'), F.expr('percentile(_log_time, 0.5)').alias('_median'))
               .select('item_id', ((F.col('_n') * F.col('_median') + F.lit(shrink * overall))
                                   / (F.col('_n') + F.lit(shrink))).alias('game_typical_log_time')))
    user_partition, game_partition = Window.partitionBy('user_id'), Window.partitionBy('item_id')
    n_user, pull = F.col('user_positive_games'), float(config['user_percentile_shrinkage'])
    enough_user = n_user >= config['min_user_played_games']
    scored = (positive.join(typical, 'item_id')
              .withColumn('relative_engagement', F.col('_log_time') - F.col('game_typical_log_time'))
              .withColumn('user_positive_games', F.count('*').over(user_partition))
              .withColumn('game_positive_players', F.count('*').over(game_partition))
              .withColumn('_user_rank', F.percent_rank().over(user_partition.orderBy('playtime_min')))
              .withColumn('_relative_rank', F.percent_rank().over(user_partition.orderBy('relative_engagement')))
              .withColumn('_game_rank', F.percent_rank().over(game_partition.orderBy('playtime_min')))
              .withColumn('user_engagement_percentile', F.when(enough_user, F.col('_user_rank')))
              .withColumn('user_relative_percentile', F.when(
                  enough_user, (n_user * F.col('_relative_rank') + F.lit(pull * 0.5)) / (n_user + F.lit(pull))))
              .withColumn('game_engagement_percentile',
                          F.when(F.col('game_positive_players') >= config['min_game_players'], F.col('_game_rank'))))
    return scored.select('user_id', 'item_id', 'user_positive_games', 'game_positive_players',
                         'game_typical_log_time', 'relative_engagement', 'user_engagement_percentile',
                         'user_relative_percentile', 'game_engagement_percentile')

# %% [markdown]
# ## 5. Turn evidence into labels and confidence weights
#
# Each owned game gets one **label source**, a readable **label**, and a
# **preference weight** between 0 and 1 (`preference_weights` in the config).
# Models use the weight, explanations use the label.
#
# | Source (checked in this order) | Label | Default weight |
# |---|---|---|
# | Unresolved conflicting reviews | unknown | as played / not played |
# | Explicit positive review | like | 1.0 |
# | Explicit negative review | not_like | 0.0, flagged negative |
# | Both relative percentiles at least the cutoff | inferred_like | 0.7 |
# | Over 120 minutes and user relative percentile above the cutoff | inferred_like | 0.4 |
# | Played, no stronger evidence | unknown | 0.15 |
# | Owned but not played, or unknown playtime | unknown | 0.0 |
#
# Owned-but-unplayed is **not** a negative label: the player may not have
# started it yet. Spark's implicit ALS ignores a rating of 0, so a model that
# wants to use unplayed games or explicit dislikes must give them a negative
# value (`play_status` and `is_explicit_negative` make that possible).

# %%
def preference_labels(interactions, signals, reviews, config):
    weights, cutoff = config['preference_weights'], config['engagement_percentile_cutoff']
    result = (interactions.join(signals, ['user_id', 'item_id'], 'left')
              .join(reviews, ['user_id', 'item_id'], 'left')
              .fillna(False, subset=['has_review', 'review_conflict']))
    played = F.coalesce(F.col('playtime_min') > 0, F.lit(False))
    both = ((F.col('user_relative_percentile') >= cutoff) & (F.col('game_engagement_percentile') >= cutoff))
    long_relative = ((F.col('playtime_min') > config['long_playtime_threshold_minutes']) &
                     (F.col('user_relative_percentile') > cutoff))
    source = (F.when(F.col('review_conflict'), 'unresolved_review_conflict')
              .when(F.col('review_recommend') == True, 'explicit_like')
              .when(F.col('review_recommend') == False, 'explicit_not_like')
              .when(both, 'both_playtime_signals')
              .when(long_relative, 'long_playtime_relative_engagement')
              .when(played, 'played_low_evidence')
              .otherwise('not_played'))
    weight_of = F.create_map(*[x for key, value in weights.items() for x in (F.lit(key), F.lit(float(value)))])
    fallback = F.when(played, F.lit(float(weights['played_low_evidence']))).otherwise(F.lit(float(weights['not_played'])))
    return (result.withColumn('label_source', source)
            .withColumn('preference_label',
                        F.when(F.col('label_source') == 'explicit_like', 'like')
                         .when(F.col('label_source') == 'explicit_not_like', 'not_like')
                         .when(F.col('label_source').isin('both_playtime_signals', 'long_playtime_relative_engagement'),
                               'inferred_like')
                         .otherwise('unknown'))
            .withColumn('preference_weight', F.when(F.col('label_source') == 'unresolved_review_conflict', fallback)
                        .otherwise(weight_of[F.col('label_source')]))
            .withColumn('is_explicit_negative', F.col('label_source') == 'explicit_not_like')
            .withColumn('like_value', F.when(F.col('preference_label').isin('like', 'inferred_like'), F.lit(True))
                        .when(F.col('preference_label') == 'not_like', F.lit(False)).otherwise(F.lit(None).cast('boolean')))
            .withColumn('review_playtime_inconsistency',
                        F.coalesce((F.col('review_recommend') == True) & (F.col('playtime_min') == 0), F.lit(False)))
            .withColumn('data_scope', F.lit('train_only')))

# %%
if __name__ == "__main__":
    signals = checkpoint(engagement_signals(train, users, config), feature_dir, 'engagement_signals')
    preferences = checkpoint(preference_labels(train, signals, train_reviews, config), feature_dir, 'preference_signals')
    (preferences.groupBy('preference_label', 'label_source')
     .agg(F.count('*').alias('pairs'), F.first('preference_weight').alias('weight'))
     .orderBy(F.desc('weight')).show(truncate=False))

# %% [markdown]
# ## 6. Score each player's genres: exposure and satisfaction
#
# Two separate scores per (player, genre), from training-visible played games:
#
# - **Exposure score**: does the player play this genre more than the average
#   player? log of the player's genre share divided by the population share.
# - **Satisfaction score**: among the games of this genre the player played,
#   is the preference weight higher than for the average player of the genre?
#
# Each played game splits one unit of weight evenly across its genres
# (`genres_clean` from step 2, so games without store genres can use their
# tags). Genres in `non_taste_genres` (how a game is sold, not what it is) are
# left out. Both scores are pulled toward the population with weight
# `genre_shrinkage` and clipped to `genre_score_clip`. Every player with at
# least one played game with a taste genre gets one row per genre. Every game
# counts, recommendable or not: taste is taste.

# %%
def user_genre_scores(preferences, config):
    non_taste = F.array(*[F.lit(g) for g in config['non_taste_genres']]).cast('array<string>')
    played = (preferences.filter(F.coalesce(F.col('playtime_min') > 0, F.lit(False)))
              .withColumn('_genres', F.array_except(F.coalesce('genres', EMPTY()), non_taste))
              .filter(F.size('_genres') > 0)
              .withColumn('_unit', F.lit(1.0) / F.size('_genres'))
              .withColumn('genre', F.explode('_genres')))
    per = played.groupBy('user_id', 'genre').agg(
        F.count('*').alias('played_games'),
        F.sum('_unit').alias('exposure_weight'),
        F.sum(F.col('_unit') * F.col('preference_weight')).alias('like_weight'))
    totals = per.groupBy('user_id').agg(F.sum('exposure_weight').alias('user_exposure'))
    genres = per.groupBy('genre').agg(F.sum('exposure_weight').alias('_e'), F.sum('like_weight').alias('_l'))
    grand = genres.agg(F.sum('_e')).first()[0]
    genres = genres.select('genre', (F.col('_e') / F.lit(grand)).alias('population_share'),
                           (F.col('_l') / F.col('_e')).alias('population_like_rate'))
    k = float(config['genre_shrinkage'])
    low, high = config['genre_score_clip']
    clip = lambda c: F.greatest(F.lit(float(low)), F.least(F.lit(float(high)), c))
    share = (F.col('exposure_weight') + k * F.col('population_share')) / (F.col('user_exposure') + k)
    rate = (F.col('like_weight') + k * F.col('population_like_rate')) / (F.col('exposure_weight') + k)
    return (totals.crossJoin(genres).join(per, ['user_id', 'genre'], 'left')
            .fillna(0, subset=['played_games', 'exposure_weight', 'like_weight'])
            .withColumn('exposure_score', clip(F.log(share / F.col('population_share'))))
            .withColumn('satisfaction_score', F.when(F.col('population_like_rate') > 0,
                                                     clip(F.log(rate / F.col('population_like_rate')))))
            .withColumn('data_scope', F.lit('train_only'))
            .select('user_id', 'genre', 'played_games', 'exposure_weight', 'like_weight', 'user_exposure',
                    'population_share', 'population_like_rate', 'exposure_score', 'satisfaction_score', 'data_scope'))

# %%
if __name__ == "__main__":
    genre_scores = checkpoint(user_genre_scores(preferences, config), feature_dir, 'user_genre_scores')
    (genre_scores.groupBy('genre').agg(F.first('population_share').alias('population_share'),
                                       F.first('population_like_rate').alias('population_like_rate'))
     .orderBy(F.desc('population_share')).show(30, truncate=False))

# %% [markdown]
# ## 7. Game popularity bands
#
# One row per game group, counted from **training data only**, so every model
# and the evaluation share one definition of "popular" and "little known":
#
# | Band | Training players (`popularity_band_edges`, default [100, 1000]) |
# |---|---|
# | `popular` | at least the second edge |
# | `mid` | from the first edge up to the second |
# | `niche` | fewer than the first edge, including nobody |
#
# A bundle of one or two well-known games plus a few lesser-known ones takes
# its well-known games from `can_anchor` (popular, has a price, and **not free**:
# a free game adds nothing to a bundle's value) and the rest from `mid` or
# `niche` games with `can_bundle`. `train_likers` counts training players with
# a `like` or `inferred_like` label: how much evidence a model has for a game.

# %%
POPULARITY_BANDS = ('popular', 'mid', 'niche')


def band_column(players, edges):
    """Popularity band of a training-player count."""
    low, high = edges
    return F.when(players >= high, 'popular').when(players >= low, 'mid').otherwise('niche')


def game_popularity(preferences, groups, config):
    counts = preferences.groupBy(F.col('item_id').alias('game_group_id')).agg(
        F.count('*').alias('train_owners'),
        F.sum(F.coalesce(F.col('playtime_min') > 0, F.lit(False)).cast('long')).alias('train_players'),
        F.sum(F.col('preference_label').isin('like', 'inferred_like').cast('long')).alias('train_likers'))
    return (groups.select('game_group_id', 'name', 'can_recommend', 'can_bundle', 'list_price', 'is_free')
            .join(counts, 'game_group_id', 'left')
            .fillna(0, subset=['train_owners', 'train_players', 'train_likers'])
            .withColumn('popularity_band', band_column(F.col('train_players'), config['popularity_band_edges']))
            .withColumn('can_anchor', (F.col('popularity_band') == 'popular') & F.col('can_bundle')
                        & F.coalesce(F.col('list_price') > 0, F.lit(False)))
            .withColumnRenamed('game_group_id', 'item_id')
            .withColumn('data_scope', F.lit('train_only'))
            .select('item_id', 'name', 'train_owners', 'train_players', 'train_likers', 'popularity_band',
                    'can_recommend', 'can_bundle', 'list_price', 'is_free', 'can_anchor', 'data_scope'))

# %%
if __name__ == "__main__":
    popularity = checkpoint(game_popularity(preferences, groups, config), feature_dir, 'game_popularity')
    (popularity.filter('can_recommend').groupBy('popularity_band')
     .agg(F.count('*').alias('recommendable'), F.sum(F.col('can_bundle').cast('long')).alias('bundle'),
          F.sum(F.col('can_anchor').cast('long')).alias('anchors'), F.sum('train_players').alias('players'))
     .orderBy('popularity_band').show())

# %% [markdown]
# ## 8. Player tiers
#
# The same tiers from two histories, plus an evaluation group:
#
# | Column | History | Use |
# |---|---|---|
# | `train_user_tier` | training games only | **anything evaluated**: choosing a model or blend weight per player |
# | `library_user_tier` | whole game library, hidden games included | serving a live player only; never in evaluation |
# | `eval_group` | training games, split players only | reporting results: by default 3-9, 10-19 and 20+ |
#
# Tiers: `no_games` (no games), `unplayed_library` (owns games, played none),
# `cold` (fewer than the first `user_tier_edges` value played), `medium`,
# `warm` (at least the second value). A cold player gets mostly content and
# popularity; a warm player mostly collaborative filtering. The two tiers
# differ for players near an edge, because two of their games are hidden.
#
# `has_personal_percentile` says whether the player has at least
# `min_user_played_games` training games, the minimum for the personal
# (user-relative) percentile. A player can be in the split with only 3, so
# some evaluated players have no personal signal; their preferences come from
# the game-relative percentile and reviews, and models need a fallback for
# them (content, genre or popularity). No test player has fewer than 3
# training games, so truly cold players are simulated with fold-in.

# %%
def user_tiers(users, enriched, train, assignments, config):
    played = lambda df, name: df.groupBy('user_id').agg(
        F.count('*').alias(f'{name}_owned_games'),
        F.sum((F.col('playtime_min') > 0).cast('long')).alias(f'{name}_played_games'))
    low, high = config['user_tier_edges']
    first, second = config['eval_group_edges']
    smallest = config['min_split_played_games'] - 2
    evaluated = assignments.filter("split = 'test'").select('user_id').withColumn('in_evaluation', F.lit(True))
    result = (users.select('user_id').join(played(enriched, 'library'), 'user_id', 'left')
              .join(played(train, 'train'), 'user_id', 'left').join(evaluated, 'user_id', 'left')
              .fillna(0, subset=['library_owned_games', 'library_played_games', 'train_owned_games',
                                 'train_played_games'])
              .fillna(False, subset=['in_evaluation']))
    tier = lambda prefix: (F.when(F.col(f'{prefix}_owned_games') == 0, 'no_games')
                           .when(F.col(f'{prefix}_played_games') == 0, 'unplayed_library')
                           .when(F.col(f'{prefix}_played_games') < low, 'cold')
                           .when(F.col(f'{prefix}_played_games') < high, 'medium').otherwise('warm'))
    t = F.col('train_played_games')
    return (result.withColumn('train_user_tier', tier('train'))
            .withColumn('library_user_tier', tier('library'))
            .withColumn('has_personal_percentile', t >= config['min_user_played_games'])
            .withColumn('eval_group', F.when(~F.col('in_evaluation'), F.lit(None).cast('string'))
                        .when(t < first, f'{smallest}-{first - 1}').when(t < second, f'{first}-{second - 1}')
                        .otherwise(f'{second}+')))

# %%
if __name__ == "__main__":
    tiers = checkpoint(user_tiers(users, enriched, train, assignments, config), feature_dir, 'user_tiers')
    tiers.groupBy('train_user_tier').count().orderBy('train_user_tier').show()
    tiers.groupBy('eval_group').count().orderBy('eval_group').show()

# %% [markdown]
# ## 9. Describe the hidden answers for evaluation
#
# Each hidden pair gets the label source and weight it would get with the full
# library visible, and the popularity band of its game in training, so results
# can be reported on five answer sets:
#
# - **all**: every hidden played game (will the player play it?);
# - **recommendable**: hidden games we allow ourselves to recommend
#   (`can_recommend`); its share is the ceiling for any model;
# - **bundle**: hidden games with a known price (`can_bundle`), the only ones a
#   budgeted bundle can contain;
# - **strong**: weight at least `strong_target_min_weight` (will the player
#   like it?);
# - **less_popular**: hidden games outside the `popular` band. About five in
#   six hidden games are popular, so the other sets mostly measure popular
#   picks; this set shows whether the lesser-known part of a bundle finds
#   games players actually play.
#
# This table is an answer key, never a model input.

# %%
def heldout_targets(enriched, users, reviews, assignments, popularity, config):
    signals = engagement_signals(enriched, users, config)
    labels = preference_labels(enriched, signals, reviews, config)
    hidden = assignments.filter("split != 'train'").select('user_id', 'item_id', 'split')
    return (labels.join(hidden, ['user_id', 'item_id'])
            .select('user_id', 'item_id', 'split', 'playtime_min', 'review_recommend', 'label_source',
                    'preference_label', 'preference_weight', 'can_recommend', 'can_bundle',
                    (F.col('preference_weight') >= config['strong_target_min_weight']).alias('strong_target'))
            .join(popularity.select('item_id', 'popularity_band'), 'item_id', 'left')
            .withColumn('data_scope', F.lit('evaluation_answer_key')))

# %%
if __name__ == "__main__":
    targets = checkpoint(heldout_targets(enriched, users, reviews, assignments, popularity, config), feature_dir, 'heldout_targets')
    targets.groupBy('split', 'can_recommend', 'strong_target').count().orderBy('split', 'can_recommend', 'strong_target').show()

# %% [markdown]
# ## 10. Check leakage and export an audit report
#
# Every feature pair must be training-visible. Hidden pairs must be absent from
# ownership features, percentiles, labels, genre scores and review summaries.
# Review-free or zero-play records must never become explicit negatives or get a
# positive weight. The answer key must contain exactly the hidden pairs, and
# every hidden game must be a game group with a popularity band.
#
# Evaluated models must read `features/train_visible_*`,
# `features/preference_signals`, `features/user_genre_scores` and
# `features/game_popularity` and `features/user_tiers` (`train_*` columns and
# `eval_group`), never the `*_full` tables or
# `features/heldout_targets`. A future demo must exclude **all** owned games;
# evaluation excludes training-visible ownership.

# %%
def validate_features(assignments, hidden, train, train_reviews, signals, preferences, genre_scores, targets,
                      tiers, users, groups, popularity, config):
    assert_unique(assignments, ['user_id', 'item_id'])
    assert_unique(preferences, ['user_id', 'item_id'])
    assert_unique(genre_scores, ['user_id', 'genre'])
    assert_unique(targets, ['user_id', 'item_id'])
    assert_unique(tiers, ['user_id'])
    for name, frame in [('train', train), ('reviews', train_reviews), ('signals', signals), ('preferences', preferences)]:
        if frame.join(hidden, ['user_id', 'item_id'], 'inner').limit(1).count():
            raise AssertionError(f'Hidden-pair leakage into {name}')
    if train.count() != preferences.count():
        raise AssertionError('Feature joins changed training ownership count')
    if hidden.join(groups.withColumnRenamed('game_group_id', 'item_id'), 'item_id', 'left_anti').limit(1).count():
        raise AssertionError('A hidden game is not a game group')
    if preferences.filter((F.col('preference_label') == 'not_like') &
                          ~F.coalesce(F.col('review_recommend') == False, F.lit(False))).limit(1).count():
        raise AssertionError('A negative label lacks an explicit negative review')
    if preferences.filter(F.col('review_conflict') & (F.col('preference_label') != 'unknown')).limit(1).count():
        raise AssertionError('Unresolved review conflict received a preference label')
    if preferences.filter(F.col('preference_weight').isNull() | (F.col('preference_weight') < 0)
                          | (F.col('preference_weight') > 1)).limit(1).count():
        raise AssertionError('Missing or invalid preference weight')
    unplayed_positive = (~F.coalesce(F.col('playtime_min') > 0, F.lit(False)) & (F.col('preference_weight') > 0)
                         & ~F.col('label_source').isin('explicit_like'))
    if preferences.filter(unplayed_positive).limit(1).count():
        raise AssertionError('An unplayed game without a positive review received a positive weight')
    for column in ['user_engagement_percentile', 'user_relative_percentile', 'game_engagement_percentile']:
        if preferences.filter((F.col(column) < 0) | (F.col(column) > 1)).limit(1).count():
            raise AssertionError(f'Invalid percentile: {column}')
    low, high = config['genre_score_clip']
    for column in ['exposure_score', 'satisfaction_score']:
        if genre_scores.filter((F.col(column) < low) | (F.col(column) > high)).limit(1).count():
            raise AssertionError(f'Genre score outside the clip range: {column}')
    if genre_scores.select('user_id').distinct().join(train.select('user_id').distinct(), 'user_id', 'left_anti').limit(1).count():
        raise AssertionError('Genre scores contain a user without training data')
    if targets.count() != hidden.count() or targets.join(hidden, ['user_id', 'item_id'], 'left_anti').limit(1).count():
        raise AssertionError('The answer key does not match the hidden pairs')
    assert_unique(popularity, ['item_id'])
    if popularity.count() != groups.count():
        raise AssertionError('Every game group needs a popularity band')
    if popularity.filter(F.col('popularity_band') != band_column(F.col('train_players'), config['popularity_band_edges'])
                         ).limit(1).count():
        raise AssertionError('A popularity band does not match its training players')
    if popularity.filter(F.col('can_anchor') & (F.col('is_free') | ~F.col('can_bundle'))).limit(1).count():
        raise AssertionError('A free or unpriced game is marked as a bundle anchor')
    if targets.filter(F.col('popularity_band').isNull()).limit(1).count():
        raise AssertionError('A hidden game has no popularity band')
    if tiers.count() != users.count():
        raise AssertionError('Every player needs a tier')
    test_users = assignments.filter("split = 'test'").select('user_id').distinct()
    if test_users.join(tiers.filter(F.col('eval_group').isNotNull()), 'user_id', 'left_anti').limit(1).count():
        raise AssertionError('A test player has no evaluation group')

# %%
if __name__ == "__main__":
    validate_features(assignments, hidden, train, train_reviews, signals, preferences, genre_scores, targets,
                      tiers, users, groups, popularity, config)
    answer_sets = {}
    for r in targets.groupBy('split').agg(F.count('*').alias('all'),
                                          F.sum(F.col('can_recommend').cast('long')).alias('recommendable'),
                                          F.sum(F.col('can_bundle').cast('long')).alias('bundle'),
                                          F.sum(F.col('strong_target').cast('long')).alias('strong'),
                                          F.sum((F.col('popularity_band') != 'popular').cast('long')).alias('less_popular'),
                                          F.sum(((F.col('popularity_band') != 'popular') & F.col('can_bundle')).cast('long'))
                                          .alias('less_popular_bundle')).collect():
        answer_sets[r['split']] = {**{k: r[k] for k in ['all', 'recommendable', 'bundle', 'strong', 'less_popular',
                                                         'less_popular_bundle']},
                                   **{f'{k}_share': round(r[k] / r['all'], 4)
                                      for k in ['recommendable', 'bundle', 'less_popular']}}
    bands = {}
    for r in (popularity.filter('can_recommend').groupBy('popularity_band')
              .agg(F.count('*').alias('recommendable'), F.sum(F.col('can_bundle').cast('long')).alias('bundle'),
                   F.sum(F.col('can_anchor').cast('long')).alias('anchors'),
                   F.sum('train_players').alias('training_plays')).collect()):
        bands[r['popularity_band']] = {k: r[k] for k in ['recommendable', 'bundle', 'anchors', 'training_plays']}
    evaluated = tiers.filter('in_evaluation')
    report = {
        'run_id': run_id, 'step': STEP, 'mode': config['mode'],
        'games_step': {k: read_report(run_dir, '02_game_cleaning')['games'][k]
                       for k in ['split_on_merged_ids', 'game_groups', 'recommendable_games']},
        'game_level_ownership_pairs': enriched.count(),
        'game_level_review_pairs': reviews.count(),
        'split_counts': counts_by(assignments, 'split'),
        'answer_sets': answer_sets,
        'popularity_bands': {'edges': config['popularity_band_edges'], 'counted_from': 'training players',
                             'recommendable_games': bands},
        'train_user_tiers': counts_by(tiers, 'train_user_tier'),
        'library_user_tiers': counts_by(tiers, 'library_user_tier'),
        'eval_groups': counts_by(evaluated, 'eval_group'),
        'evaluated_players_without_personal_percentile': evaluated.filter('not has_personal_percentile').count(),
        'evaluated_players_whose_tiers_differ': evaluated.filter('train_user_tier != library_user_tier').count(),
        'label_counts': counts_by(preferences, 'preference_label'),
        'label_source_counts': counts_by(preferences, 'label_source'),
        'signal_availability': preferences.agg(
            F.count('*').alias('train_pairs'),
            F.count('user_relative_percentile').alias('user_relative_signal_pairs'),
            F.count('game_engagement_percentile').alias('game_signal_pairs'),
            F.count('review_recommend').alias('explicit_review_pairs'),
            F.sum('preference_weight').alias('total_preference_weight')).first().asDict(),
        'genre_scores': genre_scores.agg(F.countDistinct('user_id').alias('users'),
                                         F.countDistinct('genre').alias('genres')).first().asDict(),
        'parameters': config, 'validation': 'passed',
        'limitations': ['Playtime is not proof of liking or completion.',
                        'The playtime signals are correlated with each other.',
                        'Preference weights are starting values to be tuned on the validation split.',
                        'A prefix sample is not representative of the full dataset.',
                        'Game roles come from store flags and name rules, not an authoritative list.'],
    }
    print('Report:', write_report(run_dir, STEP, report))
    print(json.dumps({k: report[k] for k in ['split_counts', 'answer_sets', 'popularity_bands', 'train_user_tiers',
                                             'eval_groups',
                                             'evaluated_players_without_personal_percentile',
                                             'evaluated_players_whose_tiers_differ', 'label_counts']}, indent=2))

# %% [markdown]
# ## 11. Inspect a small, anonymized preview and stop Spark
#
# Do not display raw usernames or review text in the demo. Keep notebook
# outputs cleared before committing.

# %%
if __name__ == "__main__":
    preferences.select('item_id', 'name', 'play_status', 'user_relative_percentile',
                       'game_engagement_percentile', 'review_recommend', 'preference_label',
                       'preference_weight').show(10, truncate=35)
    spark.stop()

# %% [markdown]
# ## References
#
# - [UCSD Steam data](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data)
# - [Spark percent_rank](https://spark.apache.org/docs/3.5.7/api/python/reference/pyspark.sql/api/pyspark.sql.functions.percent_rank.html)
# - [Steam refund policy](https://store.steampowered.com/steam_refunds/)
