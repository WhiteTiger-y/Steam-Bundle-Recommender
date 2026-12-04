# %% [markdown]
# # Step 2 of 3: Game cleaning
#
# Decides what every Steam item is, and which app IDs are one game. It writes
# two tables under `games/`:
#
# - **`item_catalog`**: one row per app ID that is owned or in the store, with
#   its role, release window, price and the game group it belongs to.
# - **`game_groups`**: one row per game. This is the table every model reads;
#   its `game_group_id` is the item ID used in `features/`.
#
# What changed compared with the single `recommendation_eligible` flag:
#
# | Problem | Rule here |
# |---|---|
# | One game split across several app IDs (single and multiplayer, remasters, packs always owned together) | Merge app IDs with exactly the same owners (at least `twin_min_owners`) into one game group |
# | Test servers, betas, SDKs and videos counted as games | A role for every item from one shared rule (`cleaning/game_rules.py`) |
# | Owned items with no store metadata | Kept as games, named from the library file |
# | HTML-escaped genres slip past the software filter | Unescaped in step 1 |
# | Games released after the August 2016 snapshot | `in_snapshot_window`; only those can be recommended |
# | Free games have no numeric price | `list_price` (0 when free) and `can_price` |
# | Games with no genres | `genres_clean` falls back to tags that are genre names |
#
# Nothing is deleted. Non-game items stay in `canonical/` and in the catalog;
# step 3 leaves them out of player features.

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
                             prepare_step, start_spark, write_report)
from cleaning.game_rules import ROLES, role_columns

STEP = '02_game_cleaning'
EMPTY = lambda: F.array().cast('array<string>')  # an empty string array (needs a Spark session)

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='01_load_sources')
    prepare_step(run_dir, STEP)
    games_dir = run_dir / 'games'
    print('Run:', run_id)
    spark = start_spark(config, 'Steam02GameCleaning')
    interactions = spark.read.parquet(str(run_dir / 'canonical/interactions'))
    store_records = spark.read.parquet(str(run_dir / 'canonical/store_records'))

# %% [markdown]
# ## 2. One store row per app ID
#
# Exact duplicates are removed. When an app ID still has several variants, the
# most complete one is kept (genres, tags, specs and name), with a stable hash
# to break ties, and `metadata_conflict` is set.

# %%
def store_games(store_records):
    payload = [c for c in store_records.columns if c != 'source_line']
    unique = store_records.dropDuplicates(payload)
    variants = unique.groupBy('item_id').count().select('item_id', (F.col('count') > 1).alias('metadata_conflict'))
    ranked = (unique.withColumn('_completeness', F.size('genres') + F.size('tags') + F.size('specs')
                                + F.col('name').isNotNull().cast('int'))
              .withColumn('_hash', F.sha2(F.to_json(F.struct(*[F.col(c) for c in payload])), 256)))
    order = Window.partitionBy('item_id').orderBy(F.desc('_completeness'), F.asc('_hash'))
    return (ranked.withColumn('_row', F.row_number().over(order)).filter('_row = 1')
            .drop('_row', '_completeness', '_hash', 'source_line').join(variants, 'item_id'))

# %% [markdown]
# ## 3. Who owns each app ID
#
# Owners, players (playtime above zero) and a fingerprint of the exact set of
# owners. These are **full-snapshot** counts: they describe the catalog and
# find duplicate app IDs, and are never used as model features. Models count
# popularity from training data only (step 3 and the evaluation harness).

# %%
def ownership_stats(interactions):
    return interactions.groupBy('item_id').agg(
        F.count('*').alias('owners'),
        F.sum((F.col('playtime_min') > 0).cast('long')).alias('players'),
        F.min('item_name').alias('library_name'),
        F.sha2(F.concat_ws(',', F.array_sort(F.collect_list('user_id'))), 256).alias('owner_set_hash'))

# %% [markdown]
# ## 4. Build the item catalog: role, release window, price, genres
#
# **Role** (`cleaning/game_rules.py`): DLC by store spec, software by store
# genre, then whole words in the name. Owned items without store metadata are
# games unless their name says otherwise (Skyrim, Arma 2, Path of Exile ...).
#
# **Snapshot window**: the ownership data was collected around August 2016. An
# item is in the window if one of our players owns it, or if its release date
# (when it has one) is on or before `snapshot_date` **and** its app ID is at or
# below the largest app ID our players own (quantile `snapshot_app_id_quantile`,
# to ignore stray outliers). App IDs are handed out in order, so the ID catches
# re-releases that carry an old date. A date that is only text ("Coming Soon")
# is outside the window.
#
# **Price**: `list_price` is the store number, 0 for free items, and null
# otherwise; `can_price` says whether it is known. Prices are 2017-18 list
# prices, not what players paid in 2016.
#
# **Genres**: `genres_clean` is the store genre list, or, when that is empty,
# the tags that are also genre names (`genres_from_tags`).

# %%
def snapshot_app_id_cutoff(owned, config):
    return owned.agg(F.expr(f"percentile(cast(item_id as bigint), {config['snapshot_app_id_quantile']})")).first()[0]


def item_catalog(store, owned, config, app_id_cutoff):
    vocabulary = sorted(r[0] for r in store.select(F.explode('genres')).distinct().collect())
    genre_names = F.array(*[F.lit(g) for g in vocabulary]) if vocabulary else EMPTY()
    catalog = (store.withColumn('metadata_available', F.lit(True))
               .join(owned, 'item_id', 'full_outer')
               .fillna(False, subset=['metadata_available', 'metadata_conflict'])
               .fillna(0, subset=['owners', 'players'])
               .withColumn('name_source', F.when(F.col('name').isNotNull(), 'store')
                           .when(F.col('library_name').isNotNull(), 'library'))
               .withColumn('name', F.coalesce('name', 'library_name'))
               .withColumn('genres', F.coalesce('genres', EMPTY()))
               .withColumn('tags', F.coalesce('tags', EMPTY()))
               .withColumn('specs', F.coalesce('specs', EMPTY())))
    role, reason = role_columns('name', 'genres', 'specs')
    snapshot = F.to_date(F.lit(config['snapshot_date']))
    app_id = F.col('item_id').cast('bigint')
    window_reason = (F.when(F.col('owners') > 0, 'owned')
                     .when(app_id > F.lit(app_id_cutoff), 'app_id_after_cutoff')
                     .when(F.col('release_date') > snapshot, 'released_after_snapshot')
                     .when(F.col('release_date').isNotNull(), 'released_before_snapshot')
                     .when(F.col('release_date_raw').isNotNull(), 'release_date_is_text')
                     .otherwise('no_date_app_id_before_cutoff'))
    in_window = window_reason.isin('owned', 'released_before_snapshot', 'no_date_app_id_before_cutoff')
    list_price = (F.when(F.col('price_numeric').isNotNull(), F.col('price_numeric'))
                  .when(F.col('is_free') == True, F.lit(0.0)))
    return (catalog.withColumn('role', role).withColumn('role_reason', reason)
            .withColumn('is_game', F.col('role') == 'game')
            .withColumn('snapshot_window_reason', window_reason)
            .withColumn('in_snapshot_window', in_window)
            .withColumn('list_price', list_price)
            .withColumn('can_price', F.col('list_price').isNotNull())
            .withColumn('genres_clean', F.when(F.size('genres') > 0, F.col('genres'))
                        .otherwise(F.array_sort(F.array_intersect('tags', genre_names))))
            .withColumn('genres_from_tags', (F.size('genres') == 0) & (F.size('genres_clean') > 0))
            .select('item_id', 'name', 'name_source', 'role', 'role_reason', 'is_game', 'metadata_available',
                    'metadata_conflict', 'owners', 'players', 'owner_set_hash', 'release_date_raw', 'release_date',
                    'release_date_precision', 'in_snapshot_window', 'snapshot_window_reason', 'price_raw',
                    'price_numeric', 'is_free', 'list_price', 'can_price', 'genres', 'genres_clean',
                    'genres_from_tags', 'tags', 'specs', 'developer', 'publisher'))

# %%
if __name__ == "__main__":
    store = store_games(store_records)
    owned = ownership_stats(interactions)
    app_id_cutoff = snapshot_app_id_cutoff(owned, config)
    print(f'Snapshot: {config["snapshot_date"]}, app ID cutoff: {app_id_cutoff:,.0f}')
    catalog_base = item_catalog(store, owned, config, app_id_cutoff)

# %% [markdown]
# ## 5. Merge app IDs that are one game
#
# Among games with at least `twin_min_owners` owners, app IDs whose owner sets
# are **exactly** identical are merged into one game group. With 50 or more
# owners that cannot be chance. Examples: Call of Duty: Black Ops II and its
# Multiplayer and Zombies apps, BioShock and BioShock Remastered, a game listed
# twice, and packs that are only ever owned together (F.E.A.R. with its two
# expansions, episodic series).
#
# Only games are merged. A test server or SDK that comes with a game is not a
# game, so it is left out of player features instead.
#
# Each group's **canonical app ID** is the member with store metadata, then the
# most players, then the smallest ID. It becomes the group's `game_group_id`,
# so the ID still points to a real Steam app.
#
# Merging fixes two problems: a hidden test game can no longer be predicted from
# its own twin in training, and co-ownership rules will not rediscover that "a
# game goes with itself".

# %%
def assign_game_groups(catalog, config):
    twins = catalog.filter(F.col('is_game') & (F.col('owners') >= config['twin_min_owners']))
    by_owners = Window.partitionBy('owner_set_hash')
    canonical_order = by_owners.orderBy(F.desc('metadata_available'), F.desc('players'),
                                        F.col('item_id').cast('bigint'))
    groups = (twins.withColumn('_size', F.count('*').over(by_owners)).filter('_size > 1')
              .withColumn('game_group_id', F.first('item_id').over(canonical_order))
              .select('item_id', 'game_group_id'))
    result = (catalog.join(groups, 'item_id', 'left')
              .withColumn('game_group_id', F.coalesce('game_group_id', 'item_id')))
    size = Window.partitionBy('game_group_id')
    return (result.withColumn('group_size', F.count('*').over(size))
            .withColumn('is_group_canonical', F.col('item_id') == F.col('game_group_id')))

# %%
if __name__ == "__main__":
    catalog = checkpoint(assign_game_groups(catalog_base, config), games_dir, 'item_catalog')
    catalog.filter('group_size > 1 and is_group_canonical').select('name', 'group_size', 'owners') \
        .orderBy(F.desc('owners')).show(15, truncate=60)

# %% [markdown]
# ## 6. One row per game
#
# `game_groups` holds every game group: metadata from the canonical app ID, the
# member IDs and names, and **full-snapshot** owner and player counts at group
# level (a player who owns two members counts once).
#
# `can_recommend` = a game, in the snapshot window, with a name. Games without
# store metadata can be recommended (collaborative filtering and popularity
# only need the ID); the content model needs `genres_clean` or `tags`, and
# budgeted bundles need `can_price`, so those steps check their own column.

# %%
def game_groups(catalog, interactions):
    games = catalog.filter('is_game')
    members = games.groupBy('game_group_id').agg(
        F.count('*').alias('member_count'),
        F.array_sort(F.collect_list('item_id')).alias('member_item_ids'),
        F.array_sort(F.collect_list('name')).alias('member_names'),
        bool_any('in_snapshot_window').alias('in_snapshot_window'))
    canonical = games.filter('is_group_canonical').select(
        'game_group_id', 'name', 'name_source', 'metadata_available', 'release_date', 'release_date_precision',
        'list_price', 'can_price', 'is_free', 'genres_clean', 'genres_from_tags', 'tags', 'specs',
        'developer', 'publisher')
    per_player = (interactions.join(games.select('item_id', 'game_group_id'), 'item_id')
                  .groupBy('game_group_id', 'user_id')
                  .agg(F.max(F.coalesce(F.col('playtime_min') > 0, F.lit(False)).cast('int')).alias('_played')))
    popularity = per_player.groupBy('game_group_id').agg(F.count('*').alias('owners'), F.sum('_played').alias('players'))
    return (canonical.join(members, 'game_group_id').join(popularity, 'game_group_id', 'left')
            .fillna(0, subset=['owners', 'players'])
            .withColumn('can_recommend', F.col('in_snapshot_window') & F.col('name').isNotNull())
            .withColumn('data_scope', F.lit('catalog_full_snapshot_counts')))

# %%
if __name__ == "__main__":
    groups = checkpoint(game_groups(catalog, interactions), games_dir, 'game_groups')
    catalog.groupBy('role').agg(F.count('*').alias('items'), F.sum('owners').alias('ownership_rows')) \
        .orderBy(F.desc('ownership_rows')).show()

# %% [markdown]
# ## 7. Validate and report
#
# Fail if an app ID appears twice, an owned app ID is missing from the catalog,
# a game has no group, a group lacks exactly one canonical member, two game
# groups still have identical owner sets, or a recommendable game is not a game
# in the window.

# %%
def validate_games(catalog, groups, interactions, config):
    assert_unique(catalog, ['item_id'])
    assert_unique(groups, ['game_group_id'])
    if catalog.filter(~F.col('role').isin(*ROLES)).limit(1).count():
        raise AssertionError('Unknown role')
    if interactions.select('item_id').distinct().join(catalog, 'item_id', 'left_anti').limit(1).count():
        raise AssertionError('An owned app ID is missing from the catalog')
    game_items = catalog.filter('is_game')
    if game_items.join(groups, 'game_group_id', 'left_anti').limit(1).count():
        raise AssertionError('A game has no game group')
    canonical = game_items.groupBy('game_group_id').agg(F.sum(F.col('is_group_canonical').cast('int')).alias('n'))
    if canonical.filter('n != 1').limit(1).count():
        raise AssertionError('A game group needs exactly one canonical app ID')
    if catalog.filter(~F.col('is_game') & (F.col('group_size') > 1)).limit(1).count():
        raise AssertionError('A non-game item was merged into a game group')
    twins = (game_items.filter(F.col('owners') >= config['twin_min_owners'])
             .groupBy('owner_set_hash').agg(F.countDistinct('game_group_id').alias('n')))
    if twins.filter('n > 1').limit(1).count():
        raise AssertionError('Two game groups still have identical owners')
    if groups.filter(F.col('can_recommend') & ~F.col('in_snapshot_window')).limit(1).count():
        raise AssertionError('A recommendable game is outside the snapshot window')
    if groups.filter(F.col('list_price') < 0).limit(1).count():
        raise AssertionError('Negative price')


def game_report(catalog, groups, interactions, app_id_cutoff):
    owned_rows = interactions.join(catalog.select('item_id', 'role'), 'item_id')
    zero = owned_rows.filter('playtime_min = 0')
    merged = catalog.filter('is_game and group_size > 1')
    recommendable = groups.filter('can_recommend')
    return {
        'snapshot_app_id_cutoff': int(app_id_cutoff),
        'split_on_merged_ids': True,
        'catalog_items': catalog.count(),
        'items_by_role': counts_by(catalog, 'role'),
        'ownership_rows_by_role': counts_by(owned_rows, 'role'),
        'zero_playtime_rows_by_role': counts_by(zero, 'role'),
        'owned_games_without_store_metadata': catalog.filter('is_game and owners > 0 and not metadata_available').count(),
        'merged_app_ids': merged.count(),
        'merged_groups': merged.select('game_group_id').distinct().count(),
        'game_groups': groups.count(),
        'recommendable_games': recommendable.count(),
        'recommendable_without_store_metadata': recommendable.filter('not metadata_available').count(),
        'recommendable_with_price': recommendable.filter('can_price').count(),
        'recommendable_free': recommendable.filter('list_price = 0').count(),
        'recommendable_with_genres': recommendable.filter(F.size('genres_clean') > 0).count(),
        'recommendable_genres_from_tags': recommendable.filter('genres_from_tags').count(),
        'games_by_window_reason': counts_by(catalog.filter('is_game'), 'snapshot_window_reason'),
        'most_owned_non_games': [
            {'name': r['name'], 'role': r['role'], 'owners': r['owners']}
            for r in catalog.filter('not is_game').orderBy(F.desc('owners')).limit(15).collect()],
        'largest_merged_groups': [
            {'name': r['name'], 'members': r['member_names'], 'owners': r['owners']}
            for r in groups.filter('member_count > 1').orderBy(F.desc('owners')).limit(15).collect()],
    }

# %%
if __name__ == "__main__":
    validate_games(catalog, groups, interactions, config)
    report = {'run_id': run_id, 'step': STEP, 'parameters': {k: config[k] for k in
              ['snapshot_date', 'snapshot_app_id_quantile', 'twin_min_owners']},
              'games': game_report(catalog, groups, interactions, app_id_cutoff), 'validation': 'passed'}
    print('Report:', write_report(run_dir, STEP, report))
    print(json.dumps(report['games'], indent=2, ensure_ascii=False))
    spark.stop()
