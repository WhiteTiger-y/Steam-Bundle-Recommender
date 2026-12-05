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
# | Problem | Rule here |
# |---|---|
# | One game split across several app IDs (single and multiplayer, remasters, a second listing) | Merge only the app IDs listed in the reviewed table `cleaning/reference/same_game_app_ids.csv` |
# | Different games handed out together (F.E.A.R. and its expansions, episodic series) | Keep them separate; mark them with a shared `co_owned_set_id` so step 3 keeps them in training and co-ownership mining can skip them |
# | Test servers, betas, SDKs and videos counted as games | A role for every item from one shared rule (`cleaning/game_rules.py`), corrected by app ID in `cleaning/reference/item_role_overrides.csv` |
# | Owned items with no store metadata | Kept as games, named from the library file, marked `needs_review` |
# | HTML-escaped genres slip past the software filter | Unescaped in step 1 |
# | Games released after the August 2016 snapshot | `in_snapshot_window` (an estimate); only those can be recommended |
# | Free games have no numeric price | `list_price` (0 when free), `can_price`, and `can_bundle` |
# | Games with no genres | `genres_clean` falls back to tags that are genre names |
#
# Nothing is deleted. Non-game items stay in `canonical/` and in the catalog;
# step 3 leaves them out of player features.

# %% [markdown]
# ## 1. Continue the newest run and read the reviewed tables
#
# Two small CSV files in `cleaning/reference/` hold decisions made by people:
#
# - `same_game_app_ids.csv`: app IDs that are **one game** (rows sharing a
#   `same_game` label). Add a row only after checking that the apps really are
#   the same game, for example a multiplayer part, a remaster given to every
#   owner, or the same game listed twice.
# - `item_role_overrides.csv`: the role of an app ID where the rules are wrong.

# %%
import csv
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
REFERENCE = ROOT / 'cleaning/reference'
EMPTY = lambda: F.array().cast('array<string>')  # an empty string array (needs a Spark session)


def read_reference(spark, folder=REFERENCE):
    """The reviewed tables as Spark frames: (same_game: item_id, same_game) and (overrides: item_id, override_role)."""
    def rows(name):
        with open(Path(folder) / name, newline='', encoding='utf-8') as stream:
            return list(csv.DictReader(stream))
    same = rows('same_game_app_ids.csv')
    overrides = rows('item_role_overrides.csv')
    for name, table in [('same_game_app_ids.csv', same), ('item_role_overrides.csv', overrides)]:
        ids = [r['app_id'].strip() for r in table]
        if len(ids) != len(set(ids)) or not all(i.isdigit() for i in ids):
            raise ValueError(f'{name}: app IDs must be numeric and listed once')
    if {r['role'] for r in overrides} - set(ROLES):
        raise ValueError(f'item_role_overrides.csv: role must be one of {ROLES}')
    labels = {}
    for r in same:
        labels.setdefault(r['same_game'], []).append(r['app_id'])
    if any(len(members) < 2 for members in labels.values()):
        raise ValueError('same_game_app_ids.csv: every same_game label needs at least two app IDs')
    return (spark.createDataFrame([(r['app_id'].strip(), r['same_game']) for r in same], 'item_id string, same_game string'),
            spark.createDataFrame([(r['app_id'].strip(), r['role']) for r in overrides], 'item_id string, override_role string'))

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
    same_game, role_overrides = read_reference(spark)
    print(f'Reviewed: {same_game.count()} app IDs that are one game, {role_overrides.count()} role overrides')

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
# find app IDs that are always owned together, and are never used as model
# features. Models count popularity from training data only.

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
# genre, then whole words in the name, then the reviewed overrides.
# `role_confidence` says where the role came from: `reviewed_override`,
# `store_flag` (DLC spec or software genre), `name_rule`, `store_metadata` (a
# store product that no rule flagged) or `library_name_only` (an owned item with
# no store metadata, such as Skyrim). The last kind is kept as a game, because
# most of them are, but **`needs_review`** is set: keeping a record and
# confirming that it is a game are different things.
#
# **Snapshot window (an estimate)**: the collection date is not given in the
# data; August 2016 is estimated from when ownership stops (EDA notebook 06).
# An item is in the window if one of our players owns it, or if its release
# date (when it has one) is on or before `snapshot_date` **and** its app ID is at
# or below the largest app ID our players own (quantile
# `snapshot_app_id_quantile`). The app ID is a helper: IDs are handed out in
# order, so it catches re-releases that carry an old date. A date that is only
# text ("Coming Soon") is outside the window. Owned items always count as in
# the window, but **`owned_after_snapshot`** flags those whose store date is
# later (such as Unturned and ARK: Survival Evolved): usually an early-access game
# whose store date is its full release, sometimes a sign that the estimate is
# off. Treat the window as an estimate, not an exact historical catalog.
#
# **Price**: `list_price` is the store number, 0 for items marked free, and
# null when unknown; `can_price` says whether it is known. Prices are 2017-18
# list prices, not what players paid in 2016.
#
# **Genres**: `genres_clean` is the store genre list, or, when that is empty,
# the tags that are also genre names (`genres_from_tags`).

# %%
def snapshot_app_id_cutoff(owned, config):
    return owned.agg(F.expr(f"percentile(cast(item_id as bigint), {config['snapshot_app_id_quantile']})")).first()[0]


def item_catalog(store, owned, config, app_id_cutoff, role_overrides):
    vocabulary = sorted(r[0] for r in store.select(F.explode('genres')).distinct().collect())
    genre_names = F.array(*[F.lit(g) for g in vocabulary]) if vocabulary else EMPTY()
    catalog = (store.withColumn('metadata_available', F.lit(True))
               .join(owned, 'item_id', 'full_outer')
               .join(role_overrides, 'item_id', 'left')
               .fillna(False, subset=['metadata_available', 'metadata_conflict'])
               .fillna(0, subset=['owners', 'players'])
               .withColumn('name_source', F.when(F.col('name').isNotNull(), 'store')
                           .when(F.col('library_name').isNotNull(), 'library'))
               .withColumn('name', F.coalesce('name', 'library_name'))
               .withColumn('genres', F.coalesce('genres', EMPTY()))
               .withColumn('tags', F.coalesce('tags', EMPTY()))
               .withColumn('specs', F.coalesce('specs', EMPTY())))
    rule_role, rule_reason = role_columns('name', 'genres', 'specs')
    overridden = F.col('override_role').isNotNull()
    confidence = (F.when(overridden, 'reviewed_override')
                  .when(F.col('_rule_reason').isin('dlc_spec', 'software_genre'), 'store_flag')
                  .when(F.col('_rule_reason').startswith('name:'), 'name_rule')
                  .when(F.col('metadata_available'), 'store_metadata')
                  .otherwise('library_name_only'))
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
    return (catalog.withColumn('_rule_role', rule_role).withColumn('_rule_reason', rule_reason)
            .withColumn('role', F.coalesce('override_role', '_rule_role'))
            .withColumn('role_reason', F.when(overridden, F.lit('reviewed_override')).otherwise(F.col('_rule_reason')))
            .withColumn('role_confidence', confidence)
            .withColumn('is_game', F.col('role') == 'game')
            .withColumn('needs_review', F.col('is_game') & (F.col('role_confidence') == 'library_name_only'))
            .withColumn('snapshot_window_reason', window_reason)
            .withColumn('in_snapshot_window', in_window)
            .withColumn('owned_after_snapshot', (F.col('owners') > 0) & F.coalesce(F.col('release_date') > snapshot, F.lit(False)))
            .withColumn('list_price', list_price)
            .withColumn('can_price', F.col('list_price').isNotNull())
            .withColumn('genres_clean', F.when(F.size('genres') > 0, F.col('genres'))
                        .otherwise(F.array_sort(F.array_intersect('tags', genre_names))))
            .withColumn('genres_from_tags', (F.size('genres') == 0) & (F.size('genres_clean') > 0))
            .select('item_id', 'name', 'name_source', 'role', 'role_reason', 'role_confidence', 'is_game',
                    'needs_review', 'metadata_available', 'metadata_conflict', 'owners', 'players', 'owner_set_hash',
                    'release_date_raw', 'release_date', 'release_date_precision', 'in_snapshot_window',
                    'snapshot_window_reason', 'owned_after_snapshot', 'price_raw', 'price_numeric', 'is_free',
                    'list_price', 'can_price', 'genres', 'genres_clean', 'genres_from_tags', 'tags', 'specs',
                    'developer', 'publisher'))

# %%
if __name__ == "__main__":
    store = store_games(store_records)
    owned = ownership_stats(interactions)
    app_id_cutoff = snapshot_app_id_cutoff(owned, config)
    print(f'Snapshot (estimate): {config["snapshot_date"]}, app ID cutoff: {app_id_cutoff:,.0f}')
    catalog_base = item_catalog(store, owned, config, app_id_cutoff, role_overrides)

# %% [markdown]
# ## 5. One game, several app IDs; and different games owned together
#
# Two relations, kept apart:
#
# - **Same game** (`game_group_id`): only the app IDs listed together in
#   `same_game_app_ids.csv` are merged, for example Call of Duty: Black Ops II
#   with its Multiplayer and Zombies apps, BioShock with BioShock Remastered, or
#   Grand Theft Auto III listed twice. Their minutes and reviews are combined in
#   step 3. The group's **canonical app ID** is the member with store metadata,
#   then the most players, then the smallest ID.
# - **Owned together** (`co_owned_set_id`): different game groups whose owner
#   sets are exactly identical (at least `twin_min_owners` owners), for example
#   F.E.A.R. and its two expansions, Geneforge 1-5, or the episodes of a series.
#   Identical owners usually mean a package that hands out several apps; it says
#   nothing about taste. These games stay separate, step 3 never picks them as
#   hidden test games (so a hidden game cannot be read off a companion in
#   training), and co-ownership mining should skip pairs inside one set.
#
# Only games take part. A test server or SDK that comes with a game is not a
# game, so it is left out of player features instead.

# %%
def assign_game_groups(catalog, same_game, config):
    listed = catalog.filter('is_game').join(same_game, 'item_id')
    canonical_order = Window.partitionBy('same_game').orderBy(
        F.desc('metadata_available'), F.desc('players'), F.col('item_id').cast('bigint'))
    merged = (listed.withColumn('game_group_id', F.first('item_id').over(canonical_order))
              .select('item_id', 'game_group_id', 'same_game'))
    result = (catalog.join(merged, 'item_id', 'left')
              .withColumn('game_group_id', F.coalesce('game_group_id', 'item_id')))
    size = Window.partitionBy('game_group_id')
    result = (result.withColumn('group_size', F.count('*').over(size))
              .withColumn('is_group_canonical', F.col('item_id') == F.col('game_group_id')))
    together = Window.partitionBy('owner_set_hash')
    co_owned = (result.filter(F.col('is_game') & (F.col('owners') >= config['twin_min_owners']))
                .withColumn('_groups', F.size(F.collect_set('game_group_id').over(together)))
                .filter('_groups > 1')
                .withColumn('co_owned_set_id', F.min(F.col('game_group_id').cast('bigint')).over(together).cast('string'))
                .select('item_id', 'co_owned_set_id'))
    return result.join(co_owned, 'item_id', 'left')

# %%
if __name__ == "__main__":
    catalog = checkpoint(assign_game_groups(catalog_base, same_game, config), games_dir, 'item_catalog')
    catalog.filter('co_owned_set_id is not null').groupBy('co_owned_set_id') \
        .agg(F.sort_array(F.collect_set('name')).alias('games'), F.max('owners').alias('owners')) \
        .orderBy(F.desc('owners')).show(10, truncate=90)

# %% [markdown]
# ## 6. One row per game
#
# `game_groups` holds every game group: metadata from the canonical app ID, the
# member IDs and names, and **full-snapshot** owner and player counts at group
# level (a player who owns two members counts once).
#
# - `can_recommend` = a game, in the snapshot window, with a name. Games
#   without store metadata can be recommended: collaborative filtering and
#   popularity only need the ID.
# - `can_bundle` = `can_recommend` and a known price. Budgeted bundles may only
#   use these. Unknown prices stay unknown; only games marked free cost 0.
# - The content model needs `genres_clean` or `tags`; it checks them itself.

# %%
def game_groups(catalog, interactions):
    games = catalog.filter('is_game')
    members = games.groupBy('game_group_id').agg(
        F.count('*').alias('member_count'),
        F.array_sort(F.collect_list('item_id')).alias('member_item_ids'),
        F.array_sort(F.collect_list('name')).alias('member_names'),
        bool_any('in_snapshot_window').alias('in_snapshot_window'),
        bool_any('owned_after_snapshot').alias('owned_after_snapshot'),
        F.max('co_owned_set_id').alias('co_owned_set_id'))
    canonical = games.filter('is_group_canonical').select(
        'game_group_id', 'name', 'name_source', 'role_confidence', 'needs_review', 'metadata_available',
        'release_date', 'release_date_precision', 'list_price', 'can_price', 'is_free', 'genres_clean',
        'genres_from_tags', 'tags', 'specs', 'developer', 'publisher')
    per_player = (interactions.join(games.select('item_id', 'game_group_id'), 'item_id')
                  .groupBy('game_group_id', 'user_id')
                  .agg(F.max(F.coalesce(F.col('playtime_min') > 0, F.lit(False)).cast('int')).alias('_played')))
    popularity = per_player.groupBy('game_group_id').agg(F.count('*').alias('owners'), F.sum('_played').alias('players'))
    return (canonical.join(members, 'game_group_id').join(popularity, 'game_group_id', 'left')
            .fillna(0, subset=['owners', 'players'])
            .withColumn('can_recommend', F.col('in_snapshot_window') & F.col('name').isNotNull())
            .withColumn('can_bundle', F.col('can_recommend') & F.col('can_price'))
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
# a reviewed app ID is unknown or not a game, a game has no group, a group lacks
# exactly one canonical member, two game groups with identical owners are not in
# one co-owned set, or a recommendable game is not a game in the window.
#
# A reviewed app ID missing from the catalog is a typo or a stale row in
# `full` mode. In `sample` mode it is expected (some reviewed apps appear only
# in libraries the sample did not read), so the IDs are listed in the report
# instead.

# %%
def validate_games(catalog, groups, interactions, same_game, role_overrides, config):
    """Raise on a broken catalog; return the reviewed app IDs absent from a sample run's catalog."""
    assert_unique(catalog, ['item_id'])
    assert_unique(groups, ['game_group_id'])
    if catalog.filter(~F.col('role').isin(*ROLES)).limit(1).count():
        raise AssertionError('Unknown role')
    if interactions.select('item_id').distinct().join(catalog, 'item_id', 'left_anti').limit(1).count():
        raise AssertionError('An owned app ID is missing from the catalog')
    absent = {}
    for name, table in [('item_role_overrides.csv', role_overrides), ('same_game_app_ids.csv', same_game)]:
        missing = sorted(r['item_id'] for r in table.join(catalog, 'item_id', 'left_anti').collect())
        if missing and config['mode'] == 'full':
            raise AssertionError(f'{name} lists app IDs that are not in the catalog: {missing}')
        if missing:
            absent[name] = missing
    not_games = [r['item_id'] for r in same_game.join(catalog.filter('not is_game'), 'item_id').collect()]
    if not_games:
        raise AssertionError(f'same_game_app_ids.csv lists app IDs that are not games: {not_games}')
    game_items = catalog.filter('is_game')
    if game_items.join(groups, 'game_group_id', 'left_anti').limit(1).count():
        raise AssertionError('A game has no game group')
    canonical = game_items.groupBy('game_group_id').agg(F.sum(F.col('is_group_canonical').cast('int')).alias('n'))
    if canonical.filter('n != 1').limit(1).count():
        raise AssertionError('A game group needs exactly one canonical app ID')
    if catalog.filter(~F.col('is_game') & ((F.col('group_size') > 1) | F.col('co_owned_set_id').isNotNull())).limit(1).count():
        raise AssertionError('A non-game item was grouped with games')
    identical = (game_items.filter(F.col('owners') >= config['twin_min_owners'])
                 .groupBy('owner_set_hash').agg(F.countDistinct('game_group_id').alias('groups'),
                                                F.countDistinct('co_owned_set_id').alias('sets'),
                                                F.count('co_owned_set_id').alias('marked'), F.count('*').alias('n')))
    if identical.filter('groups > 1 and (sets != 1 or marked != n)').limit(1).count():
        raise AssertionError('Games with identical owners must share one co-owned set')
    if groups.filter(F.col('can_recommend') & ~F.col('in_snapshot_window')).limit(1).count():
        raise AssertionError('A recommendable game is outside the snapshot window')
    if groups.filter(F.col('can_bundle') & ~(F.col('can_recommend') & F.col('can_price'))).limit(1).count():
        raise AssertionError('A bundle game must be recommendable and priced')
    if groups.filter(F.col('list_price') < 0).limit(1).count():
        raise AssertionError('Negative price')
    return absent


def game_report(catalog, groups, interactions, app_id_cutoff):
    owned_rows = interactions.join(catalog.select('item_id', 'role'), 'item_id')
    zero = owned_rows.filter('playtime_min = 0')
    merged = catalog.filter('is_game and group_size > 1')
    co_owned = catalog.filter('co_owned_set_id is not null')
    recommendable = groups.filter('can_recommend')
    return {
        'snapshot_date_is_estimate': True,
        'snapshot_app_id_cutoff': int(app_id_cutoff),
        'split_on_merged_ids': True,
        'catalog_items': catalog.count(),
        'items_by_role': counts_by(catalog, 'role'),
        'items_by_role_confidence': counts_by(catalog, 'role_confidence'),
        'ownership_rows_by_role': counts_by(owned_rows, 'role'),
        'zero_playtime_rows_by_role': counts_by(zero, 'role'),
        'games_needing_review': catalog.filter('needs_review').count(),
        'ownership_rows_of_games_needing_review': catalog.filter('needs_review').agg(F.sum('owners')).first()[0] or 0,
        'merged_app_ids': merged.count(),
        'merged_groups': merged.select('game_group_id').distinct().count(),
        'co_owned_games': co_owned.select('game_group_id').distinct().count(),
        'co_owned_sets': co_owned.select('co_owned_set_id').distinct().count(),
        'game_groups': groups.count(),
        'recommendable_games': recommendable.count(),
        'recommendable_needing_review': recommendable.filter('needs_review').count(),
        'bundle_games': groups.filter('can_bundle').count(),
        'recommendable_free': recommendable.filter('list_price = 0').count(),
        'recommendable_with_genres': recommendable.filter(F.size('genres_clean') > 0).count(),
        'recommendable_genres_from_tags': recommendable.filter('genres_from_tags').count(),
        'games_by_window_reason': counts_by(catalog.filter('is_game'), 'snapshot_window_reason'),
        'games_owned_after_snapshot': catalog.filter('is_game and owned_after_snapshot').count(),
        'most_owned_non_games': [
            {'name': r['name'], 'role': r['role'], 'owners': r['owners']}
            for r in catalog.filter('not is_game').orderBy(F.desc('owners')).limit(15).collect()],
        'merged_groups_list': [
            {'name': r['name'], 'members': r['member_names']}
            for r in groups.filter('member_count > 1').orderBy(F.desc('owners')).collect()],
    }

# %%
if __name__ == "__main__":
    absent = validate_games(catalog, groups, interactions, same_game, role_overrides, config)
    for name, ids in absent.items():
        print(f'Sample mode: {len(ids)} app IDs in {name} are not in this sample and were skipped')
    report = {'run_id': run_id, 'step': STEP, 'mode': config['mode'], 'parameters': {k: config[k] for k in
              ['snapshot_date', 'snapshot_app_id_quantile', 'twin_min_owners']},
              'games': game_report(catalog, groups, interactions, app_id_cutoff),
              'reviewed_app_ids_not_in_sample': absent, 'validation': 'passed'}
    print('Report:', write_report(run_dir, STEP, report))
    print(json.dumps({k: v for k, v in report['games'].items() if k != 'merged_groups_list'}, indent=2, ensure_ascii=False))
    spark.stop()
