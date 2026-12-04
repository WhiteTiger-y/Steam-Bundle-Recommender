# %% [markdown]
# # Steam V1 Data Cleaning and Preference Signals
#
# This notebook cleans the Australian ownership/playtime data, V1 user reviews,
# and game metadata. It then creates a frozen reconstruction split and computes
# preference evidence **from training-visible information only**.
#
# **Evidence:** explicit review votes, engagement relative to other players of
# the same game, and engagement relative to the player's own library after
# adjusting for each game's typical playtime. The playtime signals are related
# views of the same behaviour, not statistically independent evidence.
#
# **Outputs per owned game:** a readable label (`like`, `not_like`,
# `inferred_like`, `unknown`) and a confidence weight between 0 and 1. Only an
# explicit negative review is a negative; low playtime, no review and owned but
# unplayed never are. Each player also gets exposure and satisfaction scores per
# genre, and the hidden validation/test games get an evaluation answer key.
# No field in these inputs establishes game completion.
#
# Run cells from top to bottom. This computer's `config/local.json` selects
# **full mode**; the portable example uses a prefix sample of 200 complete user
# records for a quick integration check. In sample mode, reviews are restricted
# to the selected library users.
# Raw files are never edited. By default, each run writes to a new timestamped
# subdirectory under `cleaned_data/` inside the raw data folder. Set `output_dir`
# in the local config to choose another destination.

# %% [markdown]
# ## 1. Import dependencies and locate the project
#
# Python handles bounded source parsing; Spark handles deduplication, joins,
# validation, splits, and feature engineering. No full dataset is collected into
# pandas or into a Python list. Python 3.10+ and Java 17 are recommended.

# %%
import ast
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pyspark.sql import SparkSession, Window, functions as F, types as T

# Label sources that carry a configurable preference weight (see section 12).
PREFERENCE_SOURCES = ('explicit_like', 'both_playtime_signals', 'long_playtime_relative_engagement',
                      'played_low_evidence', 'not_played', 'explicit_not_like')


def project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for path in [start, *start.parents]:
        if (path / 'config/local.example.json').exists():
            return path
    raise FileNotFoundError('Open this notebook from the Steam-Bundle-Recommender project.')


def load_config(root):
    config = json.loads((root / 'config/local.example.json').read_text())
    local = root / 'config/local.json'
    if local.exists():
        config.update(json.loads(local.read_text()))
    if os.environ.get('STEAM_RAW_DIR'):
        config['raw_dir'] = os.environ['STEAM_RAW_DIR']
    if config['mode'] not in {'sample', 'full'}:
        raise ValueError('mode must be sample or full')
    for key in ['max_library_records', 'min_user_played_games', 'min_game_players',
                'min_split_played_games', 'shuffle_partitions', 'max_line_bytes',
                'max_ast_nodes', 'max_nesting_depth', 'long_playtime_threshold_minutes']:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if config['min_split_played_games'] < 3:
        raise ValueError('The split needs at least three played games: train, validation, and test.')
    if not 0 < config['engagement_percentile_cutoff'] < 1:
        raise ValueError('engagement_percentile_cutoff must be between zero and one')
    for key in ['user_percentile_shrinkage', 'game_typical_shrinkage', 'genre_shrinkage']:
        if type(config[key]) not in (int, float) or config[key] < 0:
            raise ValueError(f'{key} must be a non-negative number')
    if config['genre_shrinkage'] <= 0:
        raise ValueError('genre_shrinkage must be positive: it keeps unplayed genres away from log(0)')
    if set(config['preference_weights']) != set(PREFERENCE_SOURCES):
        raise ValueError(f'preference_weights must define exactly: {sorted(PREFERENCE_SOURCES)}')
    if not all(0 <= w <= 1 for w in config['preference_weights'].values()):
        raise ValueError('preference_weights must be between zero and one')
    low, high = config['genre_score_clip']
    if not low < 0 < high:
        raise ValueError('genre_score_clip must be [negative, positive]')
    raw_dir = (root / Path(config['raw_dir']).expanduser()).resolve()
    output_dir = config.get('output_dir')
    config['raw_dir'] = str(raw_dir)
    config['output_dir'] = str(
        (root / Path(output_dir).expanduser()).resolve() if output_dir is not None
        else raw_dir / 'cleaned_data'
    )
    return config

# %%
if __name__ == "__main__":
    ROOT = project_root()
    config = load_config(ROOT)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    run_dir = Path(config['output_dir']) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    print('Mode:', config['mode'], '| Run:', run_id)
    print('Outputs:', run_dir)

# %% [markdown]
# ## 2. Start a local Spark session
#
# Java and Python worker paths are configured before starting Spark. The project
# virtual environment is used for Python workers. Small local partition counts
# keep prototype overhead bounded; they are configurable for larger runs.
# Use a macOS UTF-8 locale before the JVM starts so Hadoop can write paths
# containing non-ASCII characters.

# %%
def find_java_home(config):
    """Return a Java home, or None to let Spark launch Java from PATH."""
    if config.get('java_home'):
        return Path(config['java_home']).expanduser()
    if os.environ.get('JAVA_HOME'):
        return Path(os.environ['JAVA_HOME'])
    # A conda-installed openjdk lives in <env>/Library (Windows) or <env> (Unix).
    for candidate in [Path(sys.prefix) / 'Library', Path(sys.prefix)]:
        if (candidate / 'bin' / ('java.exe' if os.name == 'nt' else 'java')).is_file():
            return candidate
    if shutil.which('java'):
        # A PATH entry may be a symlink or launcher, not part of a JDK home.
        return None
    raise RuntimeError('Java 17 not found. Install it (e.g. conda install -c conda-forge openjdk=17) '
                       'and add java to PATH, or set java_home in config/local.json.')


def configure_hadoop(config):
    # Windows only: Spark needs winutils.exe and hadoop.dll (Hadoop 3.3.x) in <hadoop_home>/bin to write files.
    if os.name != 'nt':
        return
    home = Path(config.get('hadoop_home') or os.environ.get('HADOOP_HOME') or 'C:/hadoop').expanduser()
    if not (home / 'bin' / 'winutils.exe').is_file():
        raise RuntimeError(f'winutils.exe not found in {home / "bin"}. Download winutils.exe and hadoop.dll '
                           'for Hadoop 3.3.x into that folder, or set hadoop_home in config/local.json.')
    os.environ['HADOOP_HOME'] = str(home)
    os.environ['PATH'] = str(home / 'bin') + os.pathsep + os.environ['PATH']


def start_spark(config):
    java_home = find_java_home(config)
    if java_home is not None:
        os.environ['JAVA_HOME'] = str(java_home)
        os.environ['PATH'] = str(java_home / 'bin') + os.pathsep + os.environ.get('PATH', '')
    configure_hadoop(config)
    os.environ['PYSPARK_PYTHON'] = sys.executable
    os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
    os.environ.setdefault('SPARK_LOCAL_IP', '127.0.0.1')
    if sys.platform == 'darwin':
        os.environ['LC_ALL'] = 'en_US.UTF-8'
    spark = (SparkSession.builder.appName('SteamV1Cleaning')
             .master(config['spark_master'])
             .config('spark.driver.memory', config['driver_memory'])
             .config('spark.sql.shuffle.partitions', config['shuffle_partitions'])
             .config('spark.sql.session.timeZone', 'UTC')
             .getOrCreate())
    # The JVM reads HADOOP_HOME only at launch; a JVM started earlier in this kernel cannot pick it up.
    if os.name == 'nt' and not spark._jvm.java.lang.System.getenv('HADOOP_HOME'):
        raise RuntimeError('This kernel started Spark before HADOOP_HOME was set. Restart the kernel and run all cells.')
    spark.sparkContext.setLogLevel('WARN')
    return spark

# %%
if __name__ == "__main__":
    spark = start_spark(config)
    print('Spark:', spark.version, '| Python:', sys.version.split()[0])

# %% [markdown]
# ## 3. Define bounded parsing and field normalization
#
# The supplied `.json` files contain Python dictionary literals. Try strict JSON
# first, then inspect a bounded AST and call `ast.literal_eval`, **never `eval`**.
# Bound line length, AST size, and nesting; quarantine failures with provenance.
# Unknown or invalid minutes remain null, distinct from recorded zero. Booleans,
# floats, and numeric strings are not silently accepted as integer minutes.
# Dates without a year remain incomplete. Identifier case is preserved.

# %%
def normalized_id(value):
    if type(value) not in (str, int):
        return None
    value = str(value).strip()
    return value or None


def game_id(value):
    value = normalized_id(value)
    return value if value and re.fullmatch(r'[0-9]+', value) else None


def text_or_none(value):
    return value.strip() or None if isinstance(value, str) else None


def normalized_strings(value):
    if not isinstance(value, list):
        return []
    return sorted({x.strip() for x in value if isinstance(x, str) and x.strip()})


def minutes_value(value):
    if value is None:
        return None, 'missing'
    if type(value) is not int or not 0 <= value <= 9223372036854775807:
        return None, 'invalid'
    return value, 'valid'


def full_review_date(value):
    if not isinstance(value, str) or not re.search(r'\b\d{4}\b', value):
        return None
    cleaned = re.sub(r'^(Posted|Last edited)\s+', '', value.strip()).rstrip('.')
    try:
        return datetime.strptime(cleaned, '%B %d, %Y').date().isoformat()
    except ValueError:
        return None


def parse_record(line, config):
    try:
        value = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        tree = ast.parse(line, mode='eval')
        stack, count = [(tree, 0)], 0
        while stack:
            node, depth = stack.pop()
            count += 1
            if count > config['max_ast_nodes'] or depth > config['max_nesting_depth']:
                raise ValueError('literal_resource_limit')
            stack.extend((child, depth+1) for child in ast.iter_child_nodes(node))
        value = ast.literal_eval(tree)
    if not isinstance(value, dict):
        raise ValueError('top_level_not_dictionary')
    stack = [(value, 0)]
    count = 0
    while stack:
        item, depth = stack.pop()
        count += 1
        if depth > config['max_nesting_depth'] or count > config['max_ast_nodes']:
            raise ValueError('record_resource_limit')
        if isinstance(item, dict):
            stack.extend((child, depth+1) for child in item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend((child, depth+1) for child in item)
    return value


def source_path(raw_dir, filename):
    for suffix in ['', '.gz']:
        path = Path(raw_dir) / (filename + suffix)
        if path.is_file():
            return path
    raise FileNotFoundError(f'Missing {filename} or {filename}.gz under {raw_dir}')


def source_records(path, config, reject, stats):
    opener = gzip.open if path.suffix == '.gz' else open
    limit = config['max_line_bytes']
    with opener(path, 'rb') as stream:
        line_number = 0
        while True:
            line = stream.readline(limit+1)
            if not line:
                break
            line_number += 1
            if len(line) > limit:
                while line and not line.endswith(b'\n'):
                    line = stream.readline(limit+1)
                stats['oversized_lines'] = stats.get('oversized_lines', 0)+1
                reject(path, line_number, 'line_too_large')
                continue
            if not line.strip():
                stats['blank_lines'] = stats.get('blank_lines', 0)+1
                continue
            stats['attempted_records'] = stats.get('attempted_records', 0)+1
            try:
                row = parse_record(line.decode('utf-8'), config)
            except (ValueError, SyntaxError, TypeError, RecursionError, UnicodeError) as exc:
                stats['parse_failures'] = stats.get('parse_failures', 0)+1
                reject(path, line_number, 'parse_error:' + type(exc).__name__)
                continue
            stats['parsed_records'] = stats.get('parsed_records', 0)+1
            yield line_number, row


def fingerprint(path, include_hash=True):
    stat = path.stat()
    result = {'name': path.name, 'bytes': stat.st_size, 'modified_ns': stat.st_mtime_ns}
    if include_hash:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        result['sha256'] = digest.hexdigest()
    return result

# %% [markdown]
# ## 4. Stream sources into typed staging records
#
# A single `.gz` archive is not a good repeatedly scanned Spark input. Normalize
# each selected source record once into standard JSON Lines, then let Spark read
# explicit schemas and write Parquet. Complete libraries are kept for sampled
# user records; individual interactions are never randomly sampled.
#
# Missing keys, malformed nested entries, and invalid IDs are quarantined. Reviews
# outside the selected sample cohort are counted, not treated as failures. Valid
# reviews without a matching ownership pair are preserved in the reviews table.
# Originals remain unchanged, and source checksums identify the input snapshot.

# %%
def stage_sources(config, run_dir):
    stage = run_dir / 'staging'
    stage.mkdir()
    names = ['australian_users_items.json', 'australian_user_reviews.json', 'steam_games.json']
    paths = {name: source_path(config['raw_dir'], name) for name in names}
    manifest = {'mode': config['mode'],
                'sample_policy': 'prefix_complete_user_records' if config['mode'] == 'sample' else 'all_source_records',
                'sources': {name: fingerprint(path, config['hash_inputs']) for name, path in paths.items()},
                'counts': {}, 'rules': config}
    selected_users = set()
    handles = {name: (stage / f'{name}.jsonl').open('w', encoding='utf-8') for name in ['users', 'interactions', 'reviews', 'games', 'quarantine']}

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
                         'item_name': text_or_none(item.get('item_name')), 'playtime_min': lifetime,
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
            numeric_price = float(price) if type(price) in (int, float) and math.isfinite(price) and price >= 0 else None
            free = True if isinstance(price, str) and price.strip().lower() in {'free', 'free to play'} else numeric_price == 0 if numeric_price is not None else None
            emit('games', {'item_id': item, 'name': text_or_none(row.get('app_name')) or text_or_none(row.get('title')),
                 'genres': normalized_strings(row.get('genres')), 'tags': normalized_strings(row.get('tags')),
                 'specs': normalized_strings(row.get('specs')), 'developer': text_or_none(row.get('developer')),
                 'publisher': text_or_none(row.get('publisher')), 'release_date_raw': text_or_none(row.get('release_date')),
                 'price_raw': repr(price), 'price_numeric': numeric_price, 'is_free': free, 'source_line': line_number})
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
# ## 5. Read explicit schemas
#
# Explicit schemas preserve nulls and empty-table behavior. They also prevent
# Spark from guessing that a boolean or malformed string is valid playtime.

# %%
def staging_tables(spark, stage):
    schemas = {
        'users': 'user_id string, steam_id string, declared_items_count long, source_items_count long, count_mismatch boolean, source_line long',
        'interactions': 'user_id string, item_id string, item_name string, playtime_min long, recent_min long, playtime_status string, recent_status string, playtime_raw string, recent_raw string, source_line long',
        'reviews': 'user_id string, item_id string, review_recommend boolean, recommend_invalid boolean, review_text string, posted_raw string, edited_raw string, posted_date string, edited_date string, effective_date string, date_incomplete boolean, source_line long',
        'games': 'item_id string, name string, genres array<string>, tags array<string>, specs array<string>, developer string, publisher string, release_date_raw string, price_raw string, price_numeric double, is_free boolean, source_line long',
        'quarantine': 'source string, source_line long, child_index long, reason string',
    }
    return {name: spark.read.schema(schema).json(str(stage / f'{name}.jsonl')) for name, schema in schemas.items()}


def checkpoint(df, directory, name):
    path = directory / name
    print(f'Writing {directory.name}/{name}', flush=True)
    df.write.mode('errorifexists').parquet(str(path))
    return df.sparkSession.read.parquet(str(path))

# %%
if __name__ == "__main__":
    raw = staging_tables(spark, stage)
    canonical_dir = run_dir / 'canonical'
    canonical_dir.mkdir()

# %% [markdown]
# ## 6. Deduplicate ownership and preserve playtime conflicts
#
# Ownership has one row per `(user_id, item_id)`. Duplicate minutes are never
# summed. A single distinct valid value is retained; conflicting valid values
# produce null cleaned minutes and a conflict flag. The original observations
# remain in staging, including invalid values. Zero remains observed non-use.
# Very high playtime and recent/lifetime inconsistencies are flagged, not deleted.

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
            .withColumn('owned', F.lit(True))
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
        F.max(F.col('count_mismatch').cast('int')).cast('boolean').alias('source_count_mismatch'),
    )
    counts = interactions.groupBy('user_id').agg(
        F.count('*').alias('owned_count'),
        F.sum((F.col('play_status') == 'played').cast('long')).alias('played_count'),
        F.sum((F.col('play_status') == 'unplayed').cast('long')).alias('unplayed_count'),
        F.sum((F.col('play_status') == 'unknown').cast('long')).alias('unknown_playtime_count'),
    )
    result = identity.join(counts, 'user_id', 'left').fillna(0, subset=['owned_count', 'played_count', 'unplayed_count', 'unknown_playtime_count'])
    return (result.withColumn('known_playtime_count', F.col('played_count')+F.col('unplayed_count'))
            .withColumn('backlog_share', F.when(F.col('known_playtime_count') > 0, F.col('unplayed_count')/F.col('known_playtime_count')))
            .withColumn('data_scope', F.lit('full_snapshot_of_selected_cohort')))

# %%
if __name__ == "__main__":
    interactions = checkpoint(clean_interactions(raw['interactions'], config), canonical_dir, 'interactions')
    users = checkpoint(clean_users(raw['users'], interactions), canonical_dir, 'users')
    users.groupBy('identity_conflict').count().show()

# %% [markdown]
# ## 7. Resolve reviews with three-state recommendation values
#
# Exact duplicates are removed. Conflicting positive/negative reviews are resolved
# only when every remaining record has a complete effective date and the latest
# date has one unambiguous known recommendation. Otherwise `review_conflict` is
# true and preference remains unknown. Same-day conflicting votes are unresolved.
# Missing or invalid votes never become negative votes. Full review records are
# retained separately from the one-row-per-pair summary for traceability.

# %%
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
    review_records = checkpoint(raw['reviews'], canonical_dir, 'review_records')
    reviews = checkpoint(clean_reviews(review_records), canonical_dir, 'reviews')
    reviews.groupBy('review_recommend', 'review_conflict').count().show()

# %% [markdown]
# ## 8. Deduplicate metadata and flag recommendation eligibility
#
# One metadata row per game prevents join multiplication. Conflicting variants
# are flagged; choose the most complete row, then a stable payload hash to break
# ties. Genre/tag arrays remain arrays, so multi-genre games do not duplicate
# ownership rows. Missing metadata is allowed in analytics.
#
# DLC and software indicators are heuristic eligibility flags, not authoritative
# product classifications. Free games remain included. `Steam Achievements`
# means support for achievements, **not this player's completion status**.

# %%
def clean_games(df):
    payload = [c for c in df.columns if c != 'source_line']
    unique = df.dropDuplicates(payload)
    variants = unique.groupBy('item_id').count().select('item_id', (F.col('count') > 1).alias('metadata_conflict'))
    result = (unique.withColumn('_completeness', F.size('genres')+F.size('tags')+F.size('specs')+F.col('name').isNotNull().cast('int'))
              .withColumn('_hash', F.sha2(F.to_json(F.struct(*[F.col(c) for c in payload])), 256)))
    order = Window.partitionBy('item_id').orderBy(F.desc('_completeness'), F.asc('_hash'))
    result = result.withColumn('_row', F.row_number().over(order)).filter('_row = 1').drop('_row', '_completeness', '_hash', 'source_line')
    software_genres = F.array(*[F.lit(x) for x in ['Utilities', 'Design & Illustration', 'Animation & Modeling', 'Audio Production', 'Video Production', 'Software Training', 'Web Publishing', 'Education']])
    return (result.join(variants, 'item_id')
            .withColumn('metadata_available', F.lit(True))
            .withColumn('genres_available', F.size('genres') > 0)
            .withColumn('is_dlc_hint', F.array_contains('specs', 'Downloadable Content'))
            .withColumn('is_software_hint', F.size(F.array_intersect('genres', software_genres)) > 0)
            .withColumn('recommendation_eligible', F.col('name').isNotNull() & ~F.col('is_dlc_hint') & ~F.col('is_software_hint')))


def enrich_interactions(interactions, games):
    result = interactions.join(games, 'item_id', 'left')
    return (result.fillna(False, subset=['metadata_available', 'genres_available', 'recommendation_eligible'])
            .withColumn('genres', F.coalesce('genres', F.array().cast('array<string>')))
            .withColumn('tags', F.coalesce('tags', F.array().cast('array<string>'))))

# %%
if __name__ == "__main__":
    games = checkpoint(clean_games(raw['games']), canonical_dir, 'games')
    enriched = checkpoint(enrich_interactions(interactions, games), canonical_dir, 'interactions_enriched')
    quarantine = checkpoint(raw['quarantine'], canonical_dir, 'quarantine')

# %% [markdown]
# ## 9. Validate canonical table contracts and measure coverage
#
# Fail on duplicate keys, invalid IDs, negative cleaned minutes, ownership loss,
# or join multiplication. Missing metadata and reviews are measured, not rejected.
# Unmatched reviews remain available; a review does not manufacture an ownership
# record or a zero-minute observation. All reported counts refer to this run's cohort.

# %%
def assert_unique(df, keys):
    if df.groupBy(*keys).count().filter('count > 1').limit(1).count():
        raise AssertionError(f'Duplicate key: {keys}')


def validate_canonical(users, interactions, reviews, games, enriched):
    for frame, keys in [(users, ['user_id']), (interactions, ['user_id', 'item_id']),
                        (reviews, ['user_id', 'item_id']), (games, ['item_id'])]:
        assert_unique(frame, keys)
        for key in keys:
            if frame.filter(F.col(key).isNull() | (F.length(F.trim(F.col(key))) == 0)).limit(1).count():
                raise AssertionError(f'Missing key: {key}')
    if interactions.filter(F.col('playtime_min') < 0).limit(1).count():
        raise AssertionError('Negative cleaned minutes')
    base_count, enriched_count = interactions.count(), enriched.count()
    if base_count != enriched_count:
        raise AssertionError('Metadata join changed ownership count')
    pairs = interactions.select('user_id', 'item_id')
    joined_count = pairs.join(reviews, ['user_id', 'item_id'], 'left').count()
    if joined_count != base_count:
        raise AssertionError('Review join changed ownership count')
    if users.agg(F.sum('owned_count')).first()[0] not in (base_count, None):
        raise AssertionError('User library totals do not reconcile')
    return {
        'users': users.count(), 'ownership_pairs': base_count, 'metadata_games': games.count(),
        'review_pairs': reviews.count(),
        'ownership_pairs_with_metadata': enriched.filter('metadata_available').count(),
        'matched_review_pairs': reviews.join(pairs, ['user_id', 'item_id'], 'left_semi').count(),
        'unmatched_review_pairs': reviews.join(pairs, ['user_id', 'item_id'], 'left_anti').count(),
        'conflicting_playtime_pairs': interactions.filter('playtime_conflict').count(),
        'conflicting_review_pairs': reviews.filter('review_conflict').count(),
        'unknown_playtime_pairs': interactions.filter("play_status = 'unknown'").count(),
        'zero_playtime_pairs': interactions.filter("play_status = 'unplayed'").count(),
    }

# %%
if __name__ == "__main__":
    quality = validate_canonical(users, interactions, reviews, games, enriched)
    quality['quarantine_records'] = quarantine.count()
    print(json.dumps(quality, indent=2))

# %% [markdown]
# ## 10. Freeze train, validation, and test assignments
#
# Eligible users have at least five valid positive-play games by default.
# Deterministic hashing selects one validation game and one test game per eligible
# user; all other ownership, including zero and unknown playtime, remains train.
# Users with conflicting Steam IDs are not eligible for behavioral inference.
#
# This is historical reconstruction, not purchase forecasting. Full-snapshot user
# analytics above are descriptive and must never be fed into evaluated models.

# %%
def make_split(interactions, users, config):
    visible = interactions.join(users.select('user_id', 'identity_conflict'), 'user_id')
    positive = visible.filter((F.col('playtime_min') > 0) & ~F.col('identity_conflict'))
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
    feature_dir = run_dir / 'features'
    feature_dir.mkdir()
    assignments = checkpoint(make_split(interactions, users, config), feature_dir, 'split_assignments')
    hidden = assignments.filter("split != 'train'").select('user_id', 'item_id')
    train = checkpoint(enriched.join(hidden, ['user_id', 'item_id'], 'left_anti'), feature_dir, 'train_visible_interactions')
    train_reviews = checkpoint(reviews.join(hidden, ['user_id', 'item_id'], 'left_anti'), feature_dir, 'train_visible_reviews')
    assignments.groupBy('split').count().show()

# %% [markdown]
# ## 11. Compute engagement signals
#
# Every signal uses only unique, positive, training-visible playtimes.
#
# - **Game-relative percentile** (`game_engagement_percentile`): this player's
#   rank among all positive-play players of the same game. Needs
#   `min_game_players` players.
# - **Typical time of a game** (`game_typical_log_time`): the median of
#   log(1 + minutes) among the game's training players, pulled toward the median
#   over all games with weight `game_typical_shrinkage`, so a game with three
#   players does not get an extreme typical time.
# - **Relative engagement**: log(1 + minutes) minus the game's typical log time.
#   Above zero means this player played the game longer than its typical player.
# - **User relative percentile** (`user_relative_percentile`): the rank of
#   relative engagement among the player's own played games, pulled toward 0.5
#   with weight `user_percentile_shrinkage`. Needs `min_user_played_games` games.
#   Ranking time *relative to each game's typical time* removes the bias against
#   short games: before, a 3-hour story game played to the end lost to any long
#   game the player had only sampled.
# - `user_engagement_percentile` keeps the earlier raw-time rank for comparison
#   only; labels no longer use it.
#
# `percent_rank = (rank - 1) / (n - 1)` gives equal values equal scores. Scores
# are null below the minimum requirements. All thresholds are validation
# hypotheses, not data deletion rules.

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
# ## 12. Turn evidence into labels and confidence weights
#
# Each owned pair gets one **label source**, a readable **label**, and a
# **preference weight** between 0 and 1 (`preference_weights` in the config).
# The weight says how much we trust that the player likes the game; models use
# the weight, explanations use the label.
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
# started it yet. Its `play_status` stays available, so a model can still treat
# it differently from never owned. Only an explicit negative review is a
# negative. The 120-minute mark is a behavioural heuristic inspired by Steam's
# refund window, not proof of enjoyment; in the earlier full run its precision against
# explicit reviews equalled the overall positive rate, so it gets a lower weight.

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
# ## 13. Score each player's genres: exposure and satisfaction
#
# Two separate scores per (player, genre), from training-visible played games:
#
# - **Exposure score**: does the player play this genre more than the average
#   player? log of the player's genre share divided by the population share.
# - **Satisfaction score**: among the games of this genre the player played,
#   is the preference weight higher than for the average player of the genre?
#   log of the player's weighted like rate divided by the genre's population rate.
#
# Recommendation should rely mainly on satisfaction; exposure explains and
# segments players. A player who plays many MMOs but rarely likes them gets a
# high exposure score and a low satisfaction score for MMO.
#
# Rules: each played game splits one unit of weight evenly across its genres, so
# a game with four genres is not counted four times. Genres in
# `non_taste_genres` (how a game is sold, not what it is) are left out. Both
# scores are pulled toward the population with weight `genre_shrinkage` and
# clipped to `genre_score_clip`. Every player with at least one played,
# eligible game with a taste genre gets one row per genre, including genres
# they never play. Only `recommendation_eligible` games are used for now; this
# will follow the game-classification changes under discussion.

# %%
def user_genre_scores(preferences, config):
    non_taste = F.array(*[F.lit(g) for g in config['non_taste_genres']]).cast('array<string>')
    played = (preferences.filter(F.coalesce(F.col('playtime_min') > 0, F.lit(False)) & F.col('recommendation_eligible'))
              .withColumn('_genres', F.array_except(F.coalesce('genres', F.array().cast('array<string>')), non_taste))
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
# ## 14. Describe the hidden answers for evaluation
#
# The validation and test games stay hidden from every feature. For evaluation
# only, each hidden pair gets the same label source and weight it would get with
# the full library visible, so results can be reported twice: on **every**
# hidden played game (will the player play it?) and on **strong targets** with a
# weight of at least `strong_target_min_weight` (will the player like it?).
# This table is an answer key, never a model input.

# %%
def heldout_targets(enriched, users, reviews, assignments, config):
    signals = engagement_signals(enriched, users, config)
    labels = preference_labels(enriched, signals, reviews, config)
    hidden = assignments.filter("split != 'train'").select('user_id', 'item_id', 'split')
    return (labels.join(hidden, ['user_id', 'item_id'])
            .select('user_id', 'item_id', 'split', 'playtime_min', 'review_recommend', 'label_source',
                    'preference_label', 'preference_weight',
                    (F.col('preference_weight') >= config['strong_target_min_weight']).alias('strong_target'))
            .withColumn('data_scope', F.lit('evaluation_answer_key')))

# %%
if __name__ == "__main__":
    targets = checkpoint(heldout_targets(enriched, users, reviews, assignments, config), feature_dir, 'heldout_targets')
    targets.groupBy('split', 'strong_target').count().orderBy('split', 'strong_target').show()

# %% [markdown]
# ## 15. Check leakage and export an audit report
#
# Every feature pair must be training-visible. Hidden pairs must be absent from
# ownership features, percentiles, labels, genre scores, and review summaries.
# Review-free or zero-play records must never become explicit negatives or get a
# positive weight. The answer key must contain exactly the hidden pairs.
#
# Full-snapshot canonical tables support descriptive charts. Evaluated models
# must read `features/train_visible_*`, `features/preference_signals` and
# `features/user_genre_scores`, not the canonical full-snapshot tables or
# `features/heldout_targets`. A future refit/demo must exclude **all** observed
# owned games; evaluation excludes only training-visible ownership.

# %%
def validate_features(assignments, hidden, train, train_reviews, signals, preferences, genre_scores, targets, config):
    assert_unique(assignments, ['user_id', 'item_id'])
    assert_unique(preferences, ['user_id', 'item_id'])
    assert_unique(genre_scores, ['user_id', 'genre'])
    assert_unique(targets, ['user_id', 'item_id'])
    for name, frame in [('train', train), ('reviews', train_reviews), ('signals', signals), ('preferences', preferences)]:
        if frame.join(hidden, ['user_id', 'item_id'], 'inner').limit(1).count():
            raise AssertionError(f'Hidden-pair leakage into {name}')
    if train.count() != preferences.count():
        raise AssertionError('Feature joins changed training ownership count')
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

# %%
if __name__ == "__main__":
    validate_features(assignments, hidden, train, train_reviews, signals, preferences, genre_scores, targets, config)
    report = {
        'run_id': run_id, 'mode': config['mode'], 'quality': quality,
        'split_counts': {r['split']: r['count'] for r in assignments.groupBy('split').count().collect()},
        'label_counts': {r['preference_label']: r['count'] for r in preferences.groupBy('preference_label').count().collect()},
        'label_source_counts': {r['label_source']: r['count'] for r in preferences.groupBy('label_source').count().collect()},
        'signal_availability': preferences.agg(
            F.count('*').alias('train_pairs'),
            F.count('user_relative_percentile').alias('user_relative_signal_pairs'),
            F.count('game_engagement_percentile').alias('game_signal_pairs'),
            F.count('review_recommend').alias('explicit_review_pairs'),
            F.sum('preference_weight').alias('total_preference_weight')).first().asDict(),
        'genre_scores': genre_scores.agg(F.countDistinct('user_id').alias('users'),
                                         F.countDistinct('genre').alias('genres')).first().asDict(),
        'heldout_targets': {f"{r['split']}_{'strong' if r['strong_target'] else 'weak'}": r['count']
                            for r in targets.groupBy('split', 'strong_target').count().collect()},
        'parameters': config, 'validation': 'passed',
        'limitations': ['Playtime is not proof of liking or completion.',
                        'The playtime signals are correlated with each other.',
                        'Preference weights are starting values to be tuned on the validation split.',
                        'A prefix sample is not representative of the full dataset.',
                        'Game metadata eligibility uses heuristics; missing joins are retained.'],
    }
    (run_dir / 'quality_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('Finished. Outputs:', run_dir)

# %% [markdown]
# ## 16. Inspect small, anonymized previews and stop Spark
#
# Inspect bounded summaries only. Do not display raw usernames or review text in
# the demo. Large tables, raw sources, local settings, and notebook execution
# artifacts are ignored by Git. Keep notebook outputs cleared before committing.

# %%
if __name__ == "__main__":
    preferences.select('item_id', 'name', 'play_status', 'user_relative_percentile',
                       'game_engagement_percentile', 'review_recommend', 'preference_label',
                       'preference_weight').show(10, truncate=35)
    spark.stop()

# %% [markdown]
# ## References and next experiments
#
# - [UCSD Steam data](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data)
# - [Spark percent_rank](https://spark.apache.org/docs/3.5.7/api/python/reference/pyspark.sql/api/pyspark.sql.functions.percent_rank.html)
# - [Steam refund policy](https://store.steampowered.com/steam_refunds/)
#
# Compare plain playtime, personal normalization, game normalization, and the
# combined signals on identical frozen splits and candidate policies. Tune
# thresholds on validation only. A separate explicit-review holdout is needed to
# evaluate prediction of stated preference; played-game recovery is not a direct
# test of love/dislike: report it next to the strong-target results from the
# answer key. Tune the preference weights, shrinkage and cutoffs on validation.
