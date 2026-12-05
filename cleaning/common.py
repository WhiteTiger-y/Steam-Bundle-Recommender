"""Shared helpers for the cleaning notebooks and the evaluation harness.

Configuration, the Spark session, bounded source parsing and run folders live
here so that every notebook reads the same rules. The notebooks run in order and
continue the same run folder:

    cleaning/01_load_sources    raw files -> staging/ and canonical/
    cleaning/02_game_cleaning   canonical/ -> games/
    cleaning/03_user_cleaning   canonical/ + games/ -> features/
    evaluation/...              features/ + games/ -> evaluation/
"""
import ast
import calendar
import gzip
import hashlib
import html
import json
import os
import re
import shutil
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

from pyspark.sql import SparkSession, functions as F

# Label sources that carry a configurable preference weight (see 03_user_cleaning, section 6).
PREFERENCE_SOURCES = ('explicit_like', 'both_playtime_signals', 'long_playtime_relative_engagement',
                      'played_low_evidence', 'not_played', 'explicit_not_like')

# Pipeline steps in order, and the run sub-folders each one writes.
STEPS = ('01_load_sources', '02_game_cleaning', '03_user_cleaning')
STEP_OUTPUTS = {'01_load_sources': ('staging', 'canonical'), '02_game_cleaning': ('games',),
                '03_user_cleaning': ('features',)}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for path in [start, *start.parents]:
        if (path / 'config/local.example.json').exists():
            return path
    raise FileNotFoundError('Open this notebook from the Steam-Bundle-Recommender project.')


def _positive_int(config, key, minimum=1):
    if type(config[key]) is not int or config[key] < minimum:
        raise ValueError(f'{key} must be an integer of at least {minimum}')


def _increasing_ints(config, key, length):
    values = config[key]
    if (not isinstance(values, list) or len(values) != length or any(type(v) is not int or v < 1 for v in values)
            or sorted(set(values)) != values):
        raise ValueError(f'{key} must be {length} increasing positive integers')


def load_config(root):
    config = json.loads((root / 'config/local.example.json').read_text())
    local = root / 'config/local.json'
    if local.exists():
        config.update(json.loads(local.read_text()))
    if os.environ.get('STEAM_RAW_DIR'):
        config['raw_dir'] = os.environ['STEAM_RAW_DIR']
    if os.environ.get('STEAM_RUN_ID'):
        config['run_id'] = os.environ['STEAM_RUN_ID']
    if config['mode'] not in {'sample', 'full'}:
        raise ValueError('mode must be sample or full')
    for key in ['max_library_records', 'min_user_played_games', 'min_game_players',
                'min_split_played_games', 'shuffle_partitions', 'max_line_bytes',
                'max_ast_nodes', 'max_nesting_depth', 'long_playtime_threshold_minutes']:
        _positive_int(config, key)
    _positive_int(config, 'twin_min_owners', 2)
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
    date.fromisoformat(config['snapshot_date'])
    if not 0 < config['snapshot_app_id_quantile'] <= 1:
        raise ValueError('snapshot_app_id_quantile must be in (0, 1]')
    _increasing_ints(config, 'user_tier_edges', 2)
    _increasing_ints(config, 'eval_group_edges', 2)
    _increasing_ints(config, 'popularity_band_edges', 2)
    if config['eval_group_edges'][0] <= config['min_split_played_games'] - 2:
        raise ValueError('eval_group_edges must start above the smallest training history of a test player')
    if not config['eval_k'] or any(type(k) is not int or k < 1 for k in config['eval_k']):
        raise ValueError('eval_k must be a list of positive integers')
    if config['eval_split'] not in {'validation', 'test'}:
        raise ValueError('eval_split must be validation or test')
    raw_dir = (root / Path(config['raw_dir']).expanduser()).resolve()
    output_dir = config.get('output_dir')
    config['raw_dir'] = str(raw_dir)
    config['output_dir'] = str(
        (root / Path(output_dir).expanduser()).resolve() if output_dir is not None
        else raw_dir / 'cleaned_data'
    )
    return config


# ---------------------------------------------------------------------------
# Run folders
# ---------------------------------------------------------------------------

def new_run(config):
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8]
    run_dir = Path(config['output_dir']) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir


def find_run(config, after):
    """The run to continue: `run_id` from the config, else the newest run whose step `after` finished."""
    base = Path(config['output_dir'])
    if config.get('run_id'):
        run_dir = base / config['run_id']
        if not (run_dir / 'reports' / f'{after}.json').exists():
            raise FileNotFoundError(f'Run {config["run_id"]} has not finished {after}.')
        return run_dir.name, run_dir
    finished = sorted(path.parent.parent for path in base.glob(f'*/reports/{after}.json'))
    if not finished:
        raise FileNotFoundError(f'No run under {base} has finished {after}. Run that notebook first.')
    return finished[-1].name, finished[-1]


def prepare_step(run_dir, step):
    """Remove this step's outputs and everything after it, so a re-run never mixes old and new tables."""
    for later in STEPS[STEPS.index(step):]:
        for name in STEP_OUTPUTS[later]:
            shutil.rmtree(run_dir / name, ignore_errors=True)
        (run_dir / 'reports' / f'{later}.json').unlink(missing_ok=True)
    shutil.rmtree(run_dir / 'evaluation', ignore_errors=True)
    for name in STEP_OUTPUTS[step]:
        (run_dir / name).mkdir(parents=True)


def write_report(run_dir, step, report):
    (run_dir / 'reports').mkdir(exist_ok=True)
    path = run_dir / 'reports' / f'{step}.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return path


def read_report(run_dir, step):
    return json.loads((run_dir / 'reports' / f'{step}.json').read_text(encoding='utf-8'))


# ---------------------------------------------------------------------------
# Spark
# ---------------------------------------------------------------------------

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


def start_spark(config, app_name='SteamBundleRecommender'):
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
    spark = (SparkSession.builder.appName(app_name)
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


def checkpoint(df, directory, name):
    path = Path(directory) / name
    print(f'Writing {Path(directory).name}/{name}', flush=True)
    df.write.mode('errorifexists').parquet(str(path))
    return df.sparkSession.read.parquet(str(path))


def assert_unique(df, keys):
    if df.groupBy(*keys).count().filter('count > 1').limit(1).count():
        raise AssertionError(f'Duplicate key: {keys}')


def counts_by(df, column):
    return {str(r[column]): r['count'] for r in df.groupBy(column).count().collect()}


# ---------------------------------------------------------------------------
# Bounded parsing and field normalization
# ---------------------------------------------------------------------------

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


def store_text(value):
    """Store text arrives HTML-escaped in places ("Design &amp; Illustration")."""
    value = text_or_none(value)
    return text_or_none(html.unescape(value)) if value else None


def normalized_strings(value):
    """Sorted, unescaped, de-duplicated non-empty strings from a list."""
    if not isinstance(value, list):
        return []
    return sorted({x for x in (store_text(v) for v in value) if x})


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


def release_date_value(value):
    """(latest possible release date as ISO text, precision) for a store date, or (None, None).

    A month or a year becomes its last day, so a game counts as released before
    the snapshot only when it certainly was. Text such as "Coming Soon" or
    "Q2 2017" stays unparsed.
    """
    if not isinstance(value, str):
        return None, None
    value = value.strip()
    for fmt in ['%Y-%m-%d', '%b %d, %Y', '%B %d, %Y']:
        try:
            return datetime.strptime(value, fmt).date().isoformat(), 'day'
        except ValueError:
            pass
    for fmt in ['%b %Y', '%B %Y']:
        try:
            first = datetime.strptime(value, fmt).date()
        except ValueError:
            continue
        return first.replace(day=calendar.monthrange(first.year, first.month)[1]).isoformat(), 'month'
    if re.fullmatch(r'(19|20)\d\d', value):
        return f'{value}-12-31', 'year'
    return None, None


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


def bool_any(column):
    """Spark aggregate: true if any row is true (nulls ignored)."""
    return F.max(F.col(column).cast('int')).cast('boolean')
