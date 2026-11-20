# %% [markdown]
# # Steam V1 Data Cleaning and Preference Signals
#
# This notebook cleans the Australian ownership/playtime data, V1 user reviews,
# and game metadata. It then creates a frozen reconstruction split and computes
# three preference signals **from training-visible information only**.
#
# **Signals:** personal engagement, engagement relative to other players of the
# same game, and explicit review recommendation. The two playtime signals are
# related views of the same behavior, not statistically independent evidence.
#
# **Labels:** `like` and `not_like` require an explicit review; `inferred_like`
# requires either both qualified playtime percentiles to meet the cutoff, or
# playtime and the personal percentile to exceed their respective cutoffs;
# all remaining cases are `unknown`. Neither low playtime nor no review proves dislike.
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
# ## 11. Compute personal and game-relative engagement
#
# Both percentiles use only unique, positive, training-visible playtimes.
# `percent_rank = (rank - 1) / (n - 1)` gives equal times equal scores. With all
# times equal, ranks are zero: ties do not manufacture evidence of unusually high
# engagement. Scores are null below the minimum history/sample requirements.
#
# Starting parameters: 10 played games per user, 20 positive players per game,
# and a 0.60 percentile cutoff. These are validation hypotheses, not established
# optimal values or cleaning/deletion rules. The minute threshold is the smallest
# observed time that satisfies the **same rank-based rule**, not a separate quantile.
#
# Without an explicit vote, a second rule infers a positive for playtime above
# 120 minutes and a personal percentile strictly above the configured cutoff.
# This path does not require a game-relative score. The two-hour mark is a
# behavioral heuristic inspired by Steam's standard refund policy, not evidence
# of purchase, refund eligibility, or enjoyment.

# %%
def engagement_signals(train, users, config):
    positive = (train.join(users.select('user_id', 'identity_conflict'), 'user_id')
                .filter((F.col('playtime_min') > 0) & ~F.col('identity_conflict')))
    user_partition, game_partition = Window.partitionBy('user_id'), Window.partitionBy('item_id')
    scored = (positive.withColumn('user_positive_games', F.count('*').over(user_partition))
              .withColumn('game_positive_players', F.count('*').over(game_partition))
              .withColumn('_user_rank', F.percent_rank().over(user_partition.orderBy('playtime_min')))
              .withColumn('_game_rank', F.percent_rank().over(game_partition.orderBy('playtime_min')))
              .withColumn('user_engagement_percentile', F.when(F.col('user_positive_games') >= config['min_user_played_games'], F.col('_user_rank')))
              .withColumn('game_engagement_percentile', F.when(F.col('game_positive_players') >= config['min_game_players'], F.col('_game_rank'))))
    cutoff = config['engagement_percentile_cutoff']
    scored = scored.withColumn('user_threshold_minutes', F.min(F.when(F.col('user_engagement_percentile') >= cutoff, F.col('playtime_min'))).over(user_partition))
    return scored.select('user_id', 'item_id', 'user_positive_games', 'game_positive_players',
                         'user_engagement_percentile', 'game_engagement_percentile', 'user_threshold_minutes')


def preference_labels(train, signals, train_reviews, config):
    result = train.join(signals, ['user_id', 'item_id'], 'left').join(train_reviews, ['user_id', 'item_id'], 'left')
    result = result.fillna(False, subset=['has_review', 'review_conflict'])
    high = ((F.col('user_engagement_percentile') >= config['engagement_percentile_cutoff']) &
            (F.col('game_engagement_percentile') >= config['engagement_percentile_cutoff']))
    long_personal = ((F.col('playtime_min') > config['long_playtime_threshold_minutes']) &
                     (F.col('user_engagement_percentile') > config['engagement_percentile_cutoff']))
    return (result.withColumn('preference_label',
                F.when(F.col('review_conflict'), 'unknown')
                 .when(F.col('review_recommend') == True, 'like')
                 .when(F.col('review_recommend') == False, 'not_like')
                 .when(high | long_personal, 'inferred_like').otherwise('unknown'))
            .withColumn('like_value', F.when(F.col('preference_label').isin('like', 'inferred_like'), F.lit(True))
                        .when(F.col('preference_label') == 'not_like', F.lit(False)).otherwise(F.lit(None).cast('boolean')))
            .withColumn('label_source', F.when(F.col('review_conflict'), 'unresolved_review_conflict')
                        .when(F.col('review_recommend').isNotNull(), 'explicit_review')
                        .when(high, 'both_playtime_signals')
                        .when(long_personal, 'long_playtime_personal_engagement')
                        .otherwise('insufficient_evidence'))
            .withColumn('review_playtime_inconsistency', F.coalesce((F.col('review_recommend') == True) & (F.col('playtime_min') == 0), F.lit(False)))
            .withColumn('data_scope', F.lit('train_only')))

# %%
if __name__ == "__main__":
    signals = checkpoint(engagement_signals(train, users, config), feature_dir, 'engagement_signals')
    preferences = checkpoint(preference_labels(train, signals, train_reviews, config), feature_dir, 'preference_signals')
    preferences.groupBy('preference_label', 'label_source').count().show(truncate=False)

# %% [markdown]
# ## 12. Check leakage and export an audit report
#
# Every feature pair must be training-visible. Hidden pairs must be absent from
# ownership features, percentiles, and review summaries. Review-free or zero-play
# records must never become explicit negatives. Features retain evidence and
# availability flags instead of silently dropping users with sparse histories.
#
# Full-snapshot canonical tables support descriptive charts. Evaluated models
# must read `features/train_visible_*` and `features/preference_signals`, not the
# canonical full-snapshot tables. A future refit/demo must exclude **all** observed
# owned games; evaluation excludes only training-visible ownership.

# %%
def validate_features(assignments, hidden, train, train_reviews, signals, preferences):
    assert_unique(assignments, ['user_id', 'item_id'])
    assert_unique(preferences, ['user_id', 'item_id'])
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
    for column in ['user_engagement_percentile', 'game_engagement_percentile']:
        if preferences.filter((F.col(column) < 0) | (F.col(column) > 1)).limit(1).count():
            raise AssertionError(f'Invalid percentile: {column}')

# %%
if __name__ == "__main__":
    validate_features(assignments, hidden, train, train_reviews, signals, preferences)
    report = {
        'run_id': run_id, 'mode': config['mode'], 'quality': quality,
        'split_counts': {r['split']: r['count'] for r in assignments.groupBy('split').count().collect()},
        'label_counts': {r['preference_label']: r['count'] for r in preferences.groupBy('preference_label').count().collect()},
        'label_source_counts': {r['label_source']: r['count'] for r in preferences.groupBy('label_source').count().collect()},
        'signal_availability': preferences.agg(
            F.count('*').alias('train_pairs'),
            F.count('user_engagement_percentile').alias('personal_signal_pairs'),
            F.count('game_engagement_percentile').alias('game_signal_pairs'),
            F.count('review_recommend').alias('explicit_review_pairs')).first().asDict(),
        'parameters': config, 'validation': 'passed',
        'limitations': ['Playtime is not proof of liking or completion.',
                        'The two playtime signals are correlated.',
                        'A prefix sample is not representative of the full dataset.',
                        'Game metadata eligibility uses heuristics; missing joins are retained.'],
    }
    (run_dir / 'quality_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('Finished. Outputs:', run_dir)

# %% [markdown]
# ## 13. Inspect small, anonymized previews and stop Spark
#
# Inspect bounded summaries only. Do not display raw usernames or review text in
# the demo. Large tables, raw sources, local settings, and notebook execution
# artifacts are ignored by Git. Keep notebook outputs cleared before committing.

# %%
if __name__ == "__main__":
    preferences.select('item_id', 'name', 'play_status', 'user_engagement_percentile',
                       'game_engagement_percentile', 'review_recommend', 'preference_label').show(10, truncate=35)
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
# test of love/dislike. Genre preferences should be derived later from the
# appropriate split, not inferred from one game alone.
