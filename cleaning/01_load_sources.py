# %% [markdown]
# # Step 1 of 3: Load the raw sources
#
# This notebook reads the three raw files once, quarantines what cannot be
# parsed, and writes typed tables that the next two steps share:
#
# | Step | Notebook | Writes |
# |---|---|---|
# | 1 | `01_load_sources` (this one) | `staging/`, `canonical/` |
# | 2 | `02_game_cleaning` | `games/`: what each Steam item is, one row per game |
# | 3 | `03_user_cleaning` | `features/`: split, preferences, genre taste, answer key |
#
# **No cleaning decision about games or players is made here.** This step only
# parses records, removes exact duplicates, keeps one ownership row per
# (player, app ID), and keeps every store record as it arrived (with HTML
# escapes decoded and release dates parsed).
#
# Each run writes to a new timestamped folder under `cleaned_data/` in the raw
# data folder (or `output_dir` in the config). Steps 2 and 3 continue the newest
# run, or the run named by `run_id` in the config. Raw files are never edited.
# The portable example config uses a prefix sample of 200 complete user records;
# this computer's `config/local.json` selects **full mode**.

# %% [markdown]
# ## 1. Locate the project and create a run
#
# Python handles bounded source parsing; Spark handles deduplication, joins and
# validation. No full dataset is collected into pandas or a Python list.
# Python 3.10+ and Java 17 are recommended.

# %%
import json
import math
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'config/local.example.json').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pyspark.sql import functions as F

from cleaning.common import (assert_unique, bool_any, checkpoint, fingerprint, game_id, load_config, new_run,
                             normalized_id, normalized_strings, minutes_value, full_review_date,
                             release_date_value, source_path, source_records, start_spark, store_text,
                             text_or_none, write_report)

STEP = '01_load_sources'

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = new_run(config)
    for name in ['staging', 'canonical']:
        (run_dir / name).mkdir()
    print('Mode:', config['mode'], '| Run:', run_id)
    print('Outputs:', run_dir)
    spark = start_spark(config, 'Steam01LoadSources')
    print('Spark:', spark.version, '| Python:', sys.version.split()[0])

# %% [markdown]
# ## 2. Stream sources into typed staging records
#
# The supplied `.json` files contain Python dictionary literals. Strict JSON is
# tried first, then a bounded AST is checked and `ast.literal_eval` is used,
# **never `eval`**. Line length, AST size and nesting are bounded; failures are
# quarantined with the source line and a reason.
#
# - Unknown or invalid minutes stay null, distinct from a recorded zero.
#   Booleans, floats and numeric strings are not accepted as minutes.
# - Review dates without a year stay incomplete.
# - Store names, genres, tags, specs, developers and publishers are
#   HTML-unescaped: some genres arrive as `Design &amp; Illustration`, which
#   would otherwise slip past the software filter.
# - Store release dates are parsed to the latest possible day (a month becomes
#   its last day), and text such as "Coming Soon" stays unparsed.
# - A text price starting with "Free" (Free, Free to Play, Free Mod) marks a
#   free item.
#
# Complete libraries are kept for sampled user records; individual
# interactions are never randomly sampled. In sample mode, reviews are limited
# to the selected users. Source checksums identify the input snapshot.

# %%
def store_price(price):
    numeric = float(price) if type(price) in (int, float) and math.isfinite(price) and price >= 0 else None
    if isinstance(price, str):
        text = price.strip().lower()
        free = True if text.startswith('free') or text == 'play for free!' else None
    else:
        free = numeric == 0 if numeric is not None else None
    return numeric, free


def stage_sources(config, run_dir):
    stage = run_dir / 'staging'
    names = ['australian_users_items.json', 'australian_user_reviews.json', 'steam_games.json']
    paths = {name: source_path(config['raw_dir'], name) for name in names}
    manifest = {'mode': config['mode'],
                'sample_policy': 'prefix_complete_user_records' if config['mode'] == 'sample' else 'all_source_records',
                'sources': {name: fingerprint(path, config['hash_inputs']) for name, path in paths.items()},
                'counts': {}, 'rules': config}
    selected_users = set()
    handles = {name: (stage / f'{name}.jsonl').open('w', encoding='utf-8')
               for name in ['users', 'interactions', 'reviews', 'games', 'quarantine']}

    def emit(table, row):
        handles[table].write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        key = 'emitted_' + table
        manifest['counts'][key] = manifest['counts'].get(key, 0)+1

    def reject(path, line_number, reason, child_index=None):
        emit('quarantine', {'source': path.name, 'source_line': line_number,
                            'child_index': child_index, 'reason': reason})

    try:
        name = names[0]
        stats = manifest['counts'][name] = {}
        count = 0
        for line_number, row in source_records(paths[name], config, reject, stats):
            count += 1
            user = normalized_id(row.get('user_id'))
            items = row.get('items')
            if not user or not isinstance(items, list):
                reject(paths[name], line_number, 'missing_user_or_invalid_items_array')
            else:
                selected_users.add(user)
                declared = row.get('items_count')
                declared = declared if type(declared) is int and declared >= 0 else None
                emit('users', {'user_id': user, 'steam_id': normalized_id(row.get('steam_id')),
                               'declared_items_count': declared, 'source_items_count': len(items),
                               'count_mismatch': declared is None or declared != len(items),
                               'source_line': line_number})
                for j, item in enumerate(items):
                    if not isinstance(item, dict) or not game_id(item.get('item_id')):
                        reject(paths[name], line_number, 'invalid_library_item', j)
                        continue
                    lifetime, status = minutes_value(item.get('playtime_forever'))
                    recent, recent_status = minutes_value(item.get('playtime_2weeks'))
                    emit('interactions', {'user_id': user, 'item_id': game_id(item.get('item_id')),
                         'item_name': store_text(item.get('item_name')), 'playtime_min': lifetime,
                         'recent_min': recent, 'playtime_status': status, 'recent_status': recent_status,
                         'playtime_raw': repr(item.get('playtime_forever')),
                         'recent_raw': repr(item.get('playtime_2weeks')), 'source_line': line_number})
            if config['mode'] == 'sample' and count >= config['max_library_records']:
                stats['stopped_at_sample_limit'] = True
                break
            if count % 10000 == 0:
                print(f'Staged {count:,} library records', flush=True)

        name = names[1]
        stats = manifest['counts'][name] = {}
        for line_number, row in source_records(paths[name], config, reject, stats):
            user, reviews = normalized_id(row.get('user_id')), row.get('reviews')
            if not user or not isinstance(reviews, list):
                reject(paths[name], line_number, 'missing_user_or_invalid_reviews_array')
                continue
            if config['mode'] == 'sample' and user not in selected_users:
                stats['outside_sample_users'] = stats.get('outside_sample_users', 0)+1
                continue
            for j, review in enumerate(reviews):
                if not isinstance(review, dict) or not game_id(review.get('item_id')):
                    reject(paths[name], line_number, 'invalid_review_item', j)
                    continue
                choice = review.get('recommend')
                choice = choice if type(choice) is bool else None
                posted_raw, edited_raw = text_or_none(review.get('posted')), text_or_none(review.get('last_edited'))
                posted, edited = full_review_date(posted_raw), full_review_date(edited_raw)
                effective = edited if edited_raw else posted
                emit('reviews', {'user_id': user, 'item_id': game_id(review.get('item_id')),
                     'review_recommend': choice, 'recommend_invalid': type(review.get('recommend')) is not bool,
                     'review_text': text_or_none(review.get('review')), 'posted_raw': posted_raw,
                     'edited_raw': edited_raw, 'posted_date': posted, 'edited_date': edited,
                     'effective_date': effective, 'date_incomplete': effective is None,
                     'source_line': line_number})

        name = names[2]
        stats = manifest['counts'][name] = {}
        for line_number, row in source_records(paths[name], config, reject, stats):
            item = game_id(row.get('id'))
            if not item:
                reject(paths[name], line_number, 'invalid_metadata_item_id')
                continue
            price = row.get('price')
            numeric_price, free = store_price(price)
            release_raw = text_or_none(row.get('release_date'))
            release, precision = release_date_value(release_raw)
            emit('games', {'item_id': item, 'name': store_text(row.get('app_name')) or store_text(row.get('title')),
                 'genres': normalized_strings(row.get('genres')), 'tags': normalized_strings(row.get('tags')),
                 'specs': normalized_strings(row.get('specs')), 'developer': store_text(row.get('developer')),
                 'publisher': store_text(row.get('publisher')), 'release_date_raw': release_raw,
                 'release_date': release, 'release_date_precision': precision,
                 'price_raw': repr(price), 'price_numeric': numeric_price, 'is_free': free,
                 'source_line': line_number})
    finally:
        for handle in handles.values():
            handle.close()
    for name, path in paths.items():
        before = manifest['sources'][name]
        after = path.stat()
        if before['bytes'] != after.st_size or before['modified_ns'] != after.st_mtime_ns:
            raise RuntimeError(f'Input changed while reading: {name}. Start a new run.')
    (run_dir / 'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return stage, manifest

# %%
if __name__ == "__main__":
    stage, manifest = stage_sources(config, run_dir)
    print(json.dumps(manifest['counts'], indent=2))

# %% [markdown]
# ## 3. Read explicit schemas
#
# Explicit schemas preserve nulls and empty-table behaviour, and stop Spark from
# guessing that a boolean or malformed string is valid playtime.

# %%
def staging_tables(spark, stage):
    schemas = {
        'users': 'user_id string, steam_id string, declared_items_count long, source_items_count long, count_mismatch boolean, source_line long',
        'interactions': 'user_id string, item_id string, item_name string, playtime_min long, recent_min long, playtime_status string, recent_status string, playtime_raw string, recent_raw string, source_line long',
        'reviews': 'user_id string, item_id string, review_recommend boolean, recommend_invalid boolean, review_text string, posted_raw string, edited_raw string, posted_date string, edited_date string, effective_date string, date_incomplete boolean, source_line long',
        'games': 'item_id string, name string, genres array<string>, tags array<string>, specs array<string>, developer string, publisher string, release_date_raw string, release_date date, release_date_precision string, price_raw string, price_numeric double, is_free boolean, source_line long',
        'quarantine': 'source string, source_line long, child_index long, reason string',
    }
    return {name: spark.read.schema(schema).json(str(stage / f'{name}.jsonl')) for name, schema in schemas.items()}

# %%
if __name__ == "__main__":
    raw = staging_tables(spark, stage)
    canonical_dir = run_dir / 'canonical'

# %% [markdown]
# ## 4. One ownership row per (player, app ID), and one row per player
#
# Duplicate minutes are never summed. A single distinct valid value is kept;
# conflicting valid values give null minutes and a conflict flag. The original
# observations stay in staging, including invalid values. Zero stays observed
# non-use. Very high playtime and recent-above-lifetime values are flagged, not
# deleted. Ownership is still per **app ID** here: step 2 decides which app IDs
# are games and which ones are the same game.

# %%
def clean_interactions(df, config):
    result = df.groupBy('user_id', 'item_id').agg(
        F.count('*').alias('source_record_count'),
        F.min('item_name').alias('item_name'),
        F.countDistinct('playtime_min').alias('_time_variants'),
        F.max('playtime_min').alias('_time'),
        F.countDistinct('recent_min').alias('_recent_variants'),
        F.max('recent_min').alias('_recent'),
        F.max((F.col('playtime_status') != 'valid').cast('int')).cast('boolean').alias('invalid_or_missing_time_present'),
    )
    return (result.withColumn('playtime_conflict', F.col('_time_variants') > 1)
            .withColumn('recent_conflict', F.col('_recent_variants') > 1)
            .withColumn('playtime_min', F.when(F.col('_time_variants') == 1, F.col('_time')))
            .withColumn('recent_min', F.when(F.col('_recent_variants') == 1, F.col('_recent')))
            .withColumn('play_status', F.when(F.col('playtime_min').isNull(), 'unknown')
                        .when(F.col('playtime_min') == 0, 'unplayed').otherwise('played'))
            .withColumn('high_playtime_flag', F.coalesce(F.col('playtime_min') > config['high_playtime_flag_minutes'], F.lit(False)))
            .withColumn('recent_exceeds_lifetime', F.coalesce(F.col('recent_min') > F.col('playtime_min'), F.lit(False)))
            .drop('_time_variants', '_time', '_recent_variants', '_recent'))


def clean_users(users, interactions):
    identity = users.groupBy('user_id').agg(
        F.count('*').alias('source_user_records'),
        F.min('steam_id').alias('steam_id'),
        (F.countDistinct('steam_id') > 1).alias('identity_conflict'),
        F.max('declared_items_count').alias('declared_items_count_max'),
        bool_any('count_mismatch').alias('source_count_mismatch'),
    )
    counts = interactions.groupBy('user_id').agg(
        F.count('*').alias('owned_items'),
        F.sum((F.col('play_status') == 'played').cast('long')).alias('played_items'),
    )
    return (identity.join(counts, 'user_id', 'left').fillna(0, subset=['owned_items', 'played_items'])
            .withColumn('data_scope', F.lit('full_snapshot_of_selected_cohort')))

# %%
if __name__ == "__main__":
    interactions = checkpoint(clean_interactions(raw['interactions'], config), canonical_dir, 'interactions')
    users = checkpoint(clean_users(raw['users'], interactions), canonical_dir, 'users')
    review_records = checkpoint(raw['reviews'], canonical_dir, 'review_records')
    store_records = checkpoint(raw['games'], canonical_dir, 'store_records')
    quarantine = checkpoint(raw['quarantine'], canonical_dir, 'quarantine')
    users.groupBy('identity_conflict').count().show()

# %% [markdown]
# ## 5. Validate and report
#
# Fail on duplicate keys, missing keys, negative minutes or library totals that
# do not reconcile. Everything else is measured, not rejected.

# %%
def validate_sources(users, interactions, review_records, store_records):
    for frame, keys in [(users, ['user_id']), (interactions, ['user_id', 'item_id'])]:
        assert_unique(frame, keys)
    for frame, keys in [(users, ['user_id']), (interactions, ['user_id', 'item_id']),
                        (review_records, ['user_id', 'item_id']), (store_records, ['item_id'])]:
        for key in keys:
            if frame.filter(F.col(key).isNull() | (F.length(F.trim(F.col(key))) == 0)).limit(1).count():
                raise AssertionError(f'Missing key: {key}')
    if interactions.filter(F.col('playtime_min') < 0).limit(1).count():
        raise AssertionError('Negative cleaned minutes')
    pairs = interactions.count()
    if users.agg(F.sum('owned_items')).first()[0] not in (pairs, None):
        raise AssertionError('User library totals do not reconcile')
    return {
        'users': users.count(), 'ownership_pairs': pairs,
        'owned_app_ids': interactions.select('item_id').distinct().count(),
        'review_records': review_records.count(), 'store_records': store_records.count(),
        'store_app_ids': store_records.select('item_id').distinct().count(),
        'identity_conflict_users': users.filter('identity_conflict').count(),
        'conflicting_playtime_pairs': interactions.filter('playtime_conflict').count(),
        'unknown_playtime_pairs': interactions.filter("play_status = 'unknown'").count(),
        'zero_playtime_pairs': interactions.filter("play_status = 'unplayed'").count(),
    }

# %%
if __name__ == "__main__":
    quality = validate_sources(users, interactions, review_records, store_records)
    quality['quarantine_records'] = quarantine.count()
    report = {'run_id': run_id, 'step': STEP, 'mode': config['mode'], 'quality': quality, 'validation': 'passed'}
    print('Report:', write_report(run_dir, STEP, report))
    print(json.dumps(quality, indent=2))
    spark.stop()
