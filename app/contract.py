"""The data contract: the Parquet tables the app reads, and a validator for them.

The app reads one folder of Parquet files, ``<table>.parquet`` per table
(``app/settings.py`` says which folder). This module is the source of truth for
those tables; ``docs/data_contract.md`` describes the same thing in prose.

- ``TABLES``: every table with its columns, types, allowed values and key.
- ``arrow_schema(name)``: the exact Arrow schema; the export job casts to it.
- ``validate_table(name, table)``: problems with one table (an empty list if
  none). Columns are a closed list: an unexpected column is an error, so a raw
  username or review text cannot slip into the app.
- ``validate_tables`` / ``validate_folder``: every table plus the checks
  across tables (known players, games and models, nothing owned is
  recommended).
- ``read_table(folder, name)``: read one table as pandas, validated.
- ``anonymize_user_id(raw)``: the one definition of the player ID.
- ``run_settings(frame)``: the run's edges, from which tiers, evaluation groups
  and popularity bands are named (``eval_group_labels``, ``user_tiers``,
  ``popularity_bands``). The app reads labels from there, never from config.

Check a folder from the command line:

    python -m app.contract                   # the configured data folder
    python -m app.contract data/app_export   # any folder
"""
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from app.settings import data_dir, user_id_salt

# ---------------------------------------------------------------------------
# Allowed values. The edges that name tiers, evaluation groups and popularity
# bands come from the run (table run_settings); the genre-score range mirrors
# config/local.example.json and must change here if the frozen run changes it.

USER_ID_PATTERN = r'^u[0-9a-f]{12}$'
USER_TIERS = ('no_games', 'unplayed_library', 'cold', 'medium', 'warm')
EVAL_GROUP_PATTERN = r'^([0-9]+-[0-9]+|[0-9]+\+)$'    # e.g. 3-9, 10-19, 20+ (see eval_group_labels)
ALL_PLAYERS = 'all players'                           # the harness's `players` value for everyone
METRIC_GROUP_PATTERN = r'^(all players|[0-9]+-[0-9]+|[0-9]+\+)$'
PLAY_STATUSES = ('played', 'unplayed', 'unknown')
PREFERENCE_LABELS = ('like', 'not_like', 'inferred_like', 'unknown')
POPULARITY_BANDS = ('popular', 'mid', 'niche')
REASON_TYPES = ('similar_players', 'genre_match', 'popular', 'hidden_gem')  # models/reasons.py REASON_TYPES
BECAUSE_REASONS = ('similar_players', 'hidden_gem')   # the reasons that may name a because_item_id
BUNDLE_REASON_TYPES = ('similar_players', 'popular', 'hidden_gem')  # models/07_bundles (Track A)
BUDGET_SOURCES = ('own_library', 'all_players')       # models/bundles.py budget_bands
ANSWER_SETS = ('all', 'recommendable', 'bundle', 'strong', 'less_popular')  # evaluation/harness.py ANSWER_SETS
SPLITS = ('validation', 'test')
RUN_MODES = ('sample', 'full', 'mock')
TIMESTAMP_PATTERN = r'^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$'
GENRE_SCORE_RANGE = (-1.0, 1.5)                       # genre_score_clip
BUNDLE_SIZE = (3, 5)
MONEY_TOLERANCE = 0.011                               # rounding to cents
BUNDLE_COLUMNS = ('list_total', 'bundle_price', 'discount', 'budget_low', 'budget_high', 'budget_source',
                  'budget_widened', 'bundle_reason')  # one value per bundle, repeated on each of its rows
SHARE_TOLERANCE = 1e-6

ARROW_TYPES = {
    'string': pa.string(),
    'int64': pa.int64(),
    'float64': pa.float64(),
    'bool': pa.bool_(),
    'list<string>': pa.list_(pa.string()),
}


@dataclass(frozen=True)
class Column:
    name: str
    type: str                        # a key of ARROW_TYPES
    nullable: bool = False
    allowed: tuple | None = None     # allowed values (strings)
    min: float | None = None         # inclusive bounds (numbers)
    max: float | None = None
    pattern: str | None = None       # full-match regex (strings)
    length: tuple | None = None      # (min, max) number of items (lists)
    doc: str = ''


@dataclass(frozen=True)
class Table:
    name: str
    doc: str
    key: tuple
    columns: tuple

    @property
    def column_names(self):
        return [c.name for c in self.columns]


def _user(doc='Anonymized player ID (see anonymize_user_id).'):
    return Column('user_id', 'string', pattern=USER_ID_PATTERN, doc=doc)


def _item(doc='Game group ID: the canonical Steam app ID with its twins merged in.'):
    return Column('item_id', 'string', doc=doc)


_RATE = dict(min=0.0, max=1.0)
_SCORE = dict(min=GENRE_SCORE_RANGE[0], max=GENRE_SCORE_RANGE[1])

TABLES = {t.name: t for t in [
    Table('player_profile', 'One row per player.', ('user_id',), (
        _user(),
        Column('user_tier', 'string', allowed=USER_TIERS, doc='Serving tier from the whole library.'),
        Column('library_owned_games', 'int64', min=0, doc='Games owned (game groups).'),
        Column('library_played_games', 'int64', min=0, doc='Owned games with playtime above zero.'),
        Column('library_unplayed_games', 'int64', min=0, doc='Owned games with zero playtime (unknown excluded).'),
        Column('backlog_share', 'float64', nullable=True, **_RATE,
               doc='library_unplayed_games / library_owned_games; null when nothing is owned.'),
        Column('eval_group', 'string', nullable=True, pattern=EVAL_GROUP_PATTERN,
               doc='Evaluation group from training history (see eval_group_labels); null when not in the split.'),
    )),
    Table('player_library', 'One row per (player, owned game).', ('user_id', 'item_id'), (
        _user(), _item(),
        Column('play_status', 'string', allowed=PLAY_STATUSES, doc='From playtime_min: unknown, unplayed (0), played.'),
        Column('playtime_min', 'int64', nullable=True, min=0, doc='Lifetime minutes; null when unknown.'),
        Column('preference_label', 'string', nullable=True, allowed=PREFERENCE_LABELS,
               doc='From preference_signals; null for the hidden validation/test games.'),
    )),
    Table('player_genres', 'One row per (player, genre).', ('user_id', 'genre'), (
        _user(),
        Column('genre', 'string', doc='A taste genre from genres_clean.'),
        Column('played_games', 'int64', min=0, doc='Played games with this genre; 0 is allowed.'),
        Column('exposure_score', 'float64', **_SCORE, doc='Plays this genre more (+) or less (-) than average.'),
        Column('satisfaction_score', 'float64', nullable=True, **_SCORE,
               doc='Likes this genre more (+) or less (-) than its average player.'),
    )),
    Table('games', 'One row per game group.', ('item_id',), (
        _item(),
        Column('name', 'string', nullable=True, doc='Display name; never null when can_recommend.'),
        Column('genres_clean', 'list<string>', doc='Store genres, or genre-named tags when there are none.'),
        Column('tags', 'list<string>', doc='Store tags.'),
        Column('list_price', 'float64', nullable=True, min=0.0, doc='2017-18 list price in USD; 0 when free.'),
        Column('can_price', 'bool', doc='list_price is known.'),
        Column('is_free', 'bool', nullable=True, doc='Store flag; null without store metadata.'),
        Column('can_recommend', 'bool', doc='A game, in the snapshot window, with a name.'),
        Column('can_bundle', 'bool', doc='can_recommend and can_price: may go into a budgeted bundle.'),
        Column('train_players', 'int64', min=0, doc='Training players (popularity as the harness counts it).'),
        Column('popularity_band', 'string', allowed=POPULARITY_BANDS,
               doc='From train_players and the run\'s popularity band edges; niche = little-known.'),
        Column('can_anchor', 'bool', doc='Popular, can_bundle and not free: a bundle\'s well-known game.'),
    )),
    Table('models', 'The models the app offers, one row each, in picker order.', ('model',), (
        Column('model', 'string', doc='Model name, as in recommendations and metrics.'),
        Column('label', 'string', doc='Display label.'),
        Column('is_default', 'bool', doc='The model the app shows first; exactly one.'),
        Column('position', 'int64', min=1, doc='Picker order, 1..n without gaps.'),
    )),
    Table('recommendations', 'Top-K list per (player, model).', ('user_id', 'model', 'rank'), (
        _user(),
        Column('model', 'string', doc='Model name, as in models and metrics.'),
        Column('rank', 'int64', min=1, doc='1 is best; 1..K without gaps.'),
        _item(),
        Column('score', 'float64', nullable=True, doc='Model score; null when the model has none.'),
        Column('reason_type', 'string', allowed=REASON_TYPES, doc='Why it is recommended.'),
        Column('because_item_id', 'string', nullable=True,
               doc='An owned game the pick resembles ("Because you played X"); only for similar_players and '
                   'hidden_gem.'),
        Column('reason_text', 'string', doc='One readable sentence for the app.'),
    )),
    Table('bundles', 'One row per bundle game, per (player, model, bundle).',
          ('user_id', 'model', 'bundle_rank', 'position'), (
        _user(),
        Column('model', 'string', doc='Model whose recommendations fill the bundle.'),
        Column('bundle_rank', 'int64', min=1, doc='1 is best; 1..n without gaps per (player, model).'),
        Column('position', 'int64', min=1, doc='Place in the bundle, 1..n (3-5) without gaps; 1 is the anchor.'),
        _item(),
        Column('list_price', 'float64', min=0.0, doc='The game\'s list price, as in games.'),
        Column('reason_type', 'string', allowed=BUNDLE_REASON_TYPES, doc='Why this game is in the bundle.'),
        Column('because_item_id', 'string', nullable=True,
               doc='An owned game the pick resembles; only for similar_players and hidden_gem.'),
        Column('reason_text', 'string', doc='One readable sentence for the app.'),
        Column('list_total', 'float64', min=0.0, doc='Sum of the bundle\'s list prices (same on every row).'),
        Column('bundle_price', 'float64', min=0.0, doc='list_total less the discount, rounded to cents.'),
        Column('discount', 'float64', min=0.0, max=1.0, doc='Bundle discount as a fraction, e.g. 0.25.'),
        Column('budget_low', 'float64', min=0.0, doc='The player\'s budget band (low end), even when widened.'),
        Column('budget_high', 'float64', min=0.0, doc='Budget band (high end).'),
        Column('budget_source', 'string', allowed=BUDGET_SOURCES,
               doc='own_library: from the player\'s paid games; all_players: the band over every player.'),
        Column('budget_widened', 'bool', doc='The band was widened to find this bundle.'),
        Column('bundle_reason', 'string', nullable=True,
               doc='One sentence on why the games go together (FP-Growth co-play rule); null when none.'),
    )),
    Table('metrics', 'Evaluation results, one row per measurement.',
          ('run_id', 'model', 'split', 'answer_set', 'eval_group', 'k'), (
        Column('run_id', 'string', doc='Frozen cleaning run ID.'),
        Column('model', 'string', doc='Model name.'),
        Column('params', 'string', doc='Model parameters as a JSON object.'),
        Column('split', 'string', allowed=SPLITS),
        Column('answer_set', 'string', allowed=ANSWER_SETS),
        Column('eval_group', 'string', pattern=METRIC_GROUP_PATTERN,
               doc="The harness's `players` value: 'all players' or an evaluation group."),
        Column('answers', 'int64', min=0, doc='Hidden games in this answer set and group.'),
        Column('k', 'int64', min=1),
        Column('hit_rate', 'float64', nullable=True, **_RATE, doc='hit@K (= recall@K); null when answers is 0.'),
        Column('ndcg', 'float64', nullable=True, **_RATE, doc='ndcg@K; null when answers is 0.'),
        Column('catalog_coverage', 'float64', nullable=True, **_RATE, doc='Per (model, split, k).'),
        Column('popular_share', 'float64', nullable=True, **_RATE, doc='Share of recommended games that are popular.'),
        Column('mid_share', 'float64', nullable=True, **_RATE, doc='Share in the mid band.'),
        Column('little_known_share', 'float64', nullable=True, **_RATE, doc='Share in the niche band.'),
        Column('novelty_bits', 'float64', nullable=True, min=0.0, doc='Per (model, split, k).'),
    )),
    Table('run_settings', 'One row: the run the tables come from, and the settings that name its labels.',
          ('run_id',), (
        Column('run_id', 'string', doc='Cleaning run ID (the run folder name); "mock-run" for mock data.'),
        Column('mode', 'string', allowed=RUN_MODES, doc='sample or full pipeline run; mock for mock data.'),
        Column('user_tier_low', 'int64', min=1, doc='user_tier_edges[0]: cold below this many played games.'),
        Column('user_tier_high', 'int64', min=1, doc='user_tier_edges[1]: warm from this many played games.'),
        Column('min_split_played_games', 'int64', min=3, doc='Played games a player needs to be in the split.'),
        Column('eval_group_low', 'int64', min=1, doc='eval_group_edges[0].'),
        Column('eval_group_high', 'int64', min=1, doc='eval_group_edges[1].'),
        Column('popularity_band_low', 'int64', min=1, doc='popularity_band_edges[0]: niche below this.'),
        Column('popularity_band_high', 'int64', min=1, doc='popularity_band_edges[1]: popular from this.'),
        Column('demo_players_per_tier', 'int64', nullable=True, min=1,
               doc='Players exported per tier; null when every player was exported.'),
        Column('exported_at', 'string', pattern=TIMESTAMP_PATTERN, doc='UTC time of the export, ISO 8601.'),
    )),
]}

# Extra tables for the Insights page. A folder may leave them out: an export made before they existed, or from a
# run without the stage behind one, is still valid, and the page says what is missing.
OPTIONAL_TABLES = {t.name: t for t in [
    Table('player_segments', 'One row per player: the group from models/09_player_segments.', ('user_id',), (
        _user(),
        Column('segment', 'string', doc='Group ID, as in segments.'),
    )),
    Table('segments', 'One row per player group, over every player of the run.', ('segment',), (
        Column('segment', 'string', doc='Group ID: S1, S2, ..., or EMPTY / UNPLAYED.'),
        Column('segment_name', 'string', doc='Readable name.'),
        Column('players', 'int64', min=1, doc='Players in the group (the whole run, not the demo sample).'),
        Column('library_games', 'float64', nullable=True, min=0.0, doc='Median games owned; null for EMPTY and UNPLAYED.'),
        Column('hours', 'float64', nullable=True, min=0.0, doc='Median hours played.'),
        Column('backlog_share', 'float64', nullable=True, **_RATE, doc='Mean share of owned games never played.'),
        Column('top_game_share', 'float64', nullable=True, **_RATE, doc='Mean share of playtime in the most-played game.'),
        Column('top_genres', 'list<string>', doc='Genres this group plays more than the average player, strongest first.'),
    )),
    Table('co_play_rules', 'FP-Growth rules from models/bundle_rules.', ('antecedent_item_id', 'consequent_item_id'), (
        Column('antecedent_item_id', 'string', doc='Players who play this game ...'),
        Column('consequent_item_id', 'string', doc='... also play this one.'),
        Column('support', 'float64', **_RATE, doc='Share of player lists with both games.'),
        Column('confidence', 'float64', **_RATE, doc='Share of the first game\'s players who also play the second.'),
        Column('lift', 'float64', min=0.0, doc='confidence / the second game\'s share among all players.'),
    )),
    Table('stage_runtimes', 'Measured time per pipeline stage (tools/time_stages.py).', ('stage',), (
        Column('position', 'int64', min=1, doc='Pipeline order.'),
        Column('stage', 'string', doc='Source file without .py.'),
        Column('seconds', 'float64', min=0.0, doc='Wall-clock time, with Spark start-up and writing.'),
        Column('mode', 'string', allowed=('sample', 'full')),
        Column('spark_master', 'string', doc='Spark master, e.g. local[4].'),
        Column('driver_memory', 'string', doc='Spark driver memory.'),
        Column('machine', 'string', doc='System and core count.'),
        Column('timed_run_id', 'string', doc='The run that was timed; may differ from run_settings.run_id.'),
        Column('note', 'string', nullable=True, doc='What the time leaves out, if anything.'),
    )),
]}
ALL_TABLES = {**TABLES, **OPTIONAL_TABLES}


class ContractError(ValueError):
    """A table breaks the data contract."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__('\n'.join(self.problems))


def anonymize_user_id(raw_user_id: str, salt: str | None = None) -> str:
    """'u' + the first 12 hex digits of sha256('<salt>:<raw user_id>').

    The same in Spark: concat(lit('u'), substring(sha2(concat_ws(':', lit(salt), user_id), 256), 1, 12)).
    """
    salt = user_id_salt() if salt is None else salt
    return 'u' + hashlib.sha256(f'{salt}:{raw_user_id}'.encode('utf-8')).hexdigest()[:12]


def eval_group_labels(min_split_played_games: int, low: int, high: int) -> tuple:
    """The evaluation groups, as cleaning/03 user_tiers names them: e.g. ('3-9', '10-19', '20+')."""
    return (f'{min_split_played_games - 2}-{low - 1}', f'{low}-{high - 1}', f'{high}+')


def popularity_bands(train_players, low: int, high: int) -> np.ndarray:
    """popular from `high` training players, mid from `low`, niche below (cleaning/03 band_column)."""
    players = np.asarray(train_players)
    return np.where(players >= high, 'popular', np.where(players >= low, 'mid', 'niche'))


def user_tiers(owned, played, low: int, high: int) -> np.ndarray:
    """Serving tiers from owned and played game counts (cleaning/03 user_tiers)."""
    owned, played = np.asarray(owned), np.asarray(played)
    return np.select([owned == 0, played == 0, played < low, played < high],
                     ['no_games', 'unplayed_library', 'cold', 'medium'], 'warm')


@dataclass(frozen=True)
class RunSettings:
    """The one row of run_settings, as plain Python values."""
    run_id: str
    mode: str
    tier_edges: tuple
    min_split_played_games: int
    eval_group_edges: tuple
    popularity_band_edges: tuple
    demo_players_per_tier: int | None
    exported_at: str

    @property
    def eval_groups(self) -> tuple:
        return eval_group_labels(self.min_split_played_games, *self.eval_group_edges)


def run_settings(frame: pd.DataFrame) -> RunSettings:
    """RunSettings from a run_settings frame (exactly one row)."""
    if len(frame) != 1:
        raise ContractError([f'run_settings: expected one row, found {len(frame)}'])
    r = frame.iloc[0]
    demo = r['demo_players_per_tier']
    return RunSettings(
        run_id=str(r['run_id']), mode=str(r['mode']),
        tier_edges=(int(r['user_tier_low']), int(r['user_tier_high'])),
        min_split_played_games=int(r['min_split_played_games']),
        eval_group_edges=(int(r['eval_group_low']), int(r['eval_group_high'])),
        popularity_band_edges=(int(r['popularity_band_low']), int(r['popularity_band_high'])),
        demo_players_per_tier=None if pd.isna(demo) else int(demo),
        exported_at=str(r['exported_at']))


def arrow_schema(name: str) -> pa.Schema:
    return pa.schema([pa.field(c.name, ARROW_TYPES[c.type]) for c in ALL_TABLES[name].columns])


def to_frame(table: pa.Table) -> pd.DataFrame:
    """pandas with plain types whoever wrote the file: pandas metadata (e.g. Int64 with pd.NA) is ignored,
    so a nullable int64 column becomes float64 with NaN."""
    return table.replace_schema_metadata(None).to_pandas()


# ---------------------------------------------------------------------------
# One table

def _type_ok(expected, actual):
    if expected == 'string':
        is_view = getattr(pa.types, 'is_string_view', lambda _: False)  # pyarrow 16+
        return pa.types.is_string(actual) or pa.types.is_large_string(actual) or is_view(actual)
    if expected == 'list<string>':
        return ((pa.types.is_list(actual) or pa.types.is_large_list(actual))
                and _type_ok('string', actual.value_type))
    return actual == ARROW_TYPES[expected]


def _n(mask):
    return int(pc.sum(mask.cast(pa.int64())).as_py() or 0)


def _examples(values, mask, n=3):
    return pc.unique(pc.filter(values, mask)).to_pylist()[:n]


def _check_column(col, data):
    problems = []
    if data.null_count and not col.nullable:
        problems.append(f'{data.null_count} null values')
    values = pc.drop_null(data)
    if not len(values):
        return problems
    if col.type == 'list<string>':
        if col.length:
            lengths = pc.list_value_length(values)
            bad = _n(pc.or_(pc.less(lengths, col.length[0]), pc.greater(lengths, col.length[1])))
            if bad:
                problems.append(f'{bad} lists without {col.length[0]}-{col.length[1]} items')
        if pc.list_flatten(values).null_count:
            problems.append('null items in lists')
        return problems
    if col.type == 'float64' and _n(pc.is_nan(values)):
        problems.append(f'{_n(pc.is_nan(values))} NaN values (use null)')
        values = pc.filter(values, pc.invert(pc.is_nan(values)))
    if col.allowed is not None:
        bad = pc.invert(pc.is_in(values.cast(pa.string()), value_set=pa.array(col.allowed, pa.string())))
        if _n(bad):
            problems.append(f'{_n(bad)} values not in {list(col.allowed)}, e.g. {_examples(values, bad)}')
    if col.pattern is not None:
        bad = pc.invert(pc.match_substring_regex(values, col.pattern))
        if _n(bad):
            problems.append(f'{_n(bad)} values do not match {col.pattern}, e.g. {_examples(values, bad)}')
    if col.min is not None and _n(pc.less(values, col.min)):
        problems.append(f'{_n(pc.less(values, col.min))} values below {col.min}')
    if col.max is not None and _n(pc.greater(values, col.max)):
        problems.append(f'{_n(pc.greater(values, col.max))} values above {col.max}')
    return problems


def _count(mask, message, unit='rows'):
    n = int(np.asarray(mask, dtype=bool).sum())
    return [f'{message} ({n} {unit})'] if n else []


def _gapless(df, groups, rank, what):
    stats = df.groupby(list(groups))[rank].agg(['max', 'count'])
    n = int((stats['max'] != stats['count']).sum())
    return [f'{rank} is not 1..n without gaps in {n} {what}'] if n else []


def _profile_rules(df):
    owned, played, unplayed = df['library_owned_games'], df['library_played_games'], df['library_unplayed_games']
    share, tier, has = df['backlog_share'], df['user_tier'], df['library_owned_games'] > 0
    expected = unplayed / owned.where(has)
    return (_count(played + unplayed > owned, 'played plus unplayed games exceed owned games')
            + _count(has & share.isna(), 'backlog_share is null for a player who owns games')
            + _count(~has & share.notna(), 'backlog_share is not null for a player who owns no games')
            + _count(has & ((share - expected).abs() > 1e-6),
                     'backlog_share is not library_unplayed_games / library_owned_games')
            + _count((tier == 'no_games') != ~has, 'user_tier no_games does not match an empty library')
            + _count((tier == 'unplayed_library') != (has & (played == 0)),
                     'user_tier unplayed_library does not match a library with nothing played'))


def _library_rules(df):
    minutes = df['playtime_min']
    expected = np.where(minutes.isna(), 'unknown', np.where(minutes == 0, 'unplayed', 'played'))
    return _count(df['play_status'].to_numpy() != expected,
                  'play_status does not match playtime_min (null = unknown, 0 = unplayed, >0 = played)')


def _games_rules(df):
    anchor = (df['popularity_band'] == 'popular') & df['can_bundle'] & (df['list_price'].fillna(0) > 0)
    return (_count(df['can_price'] != df['list_price'].notna(), 'can_price does not match list_price being known')
            + _count(df['can_recommend'] & df['name'].isna(), 'a recommendable game has no name')
            + _count(df['can_bundle'] != (df['can_recommend'] & df['can_price']),
                     'can_bundle is not can_recommend and can_price')
            + _count(df['can_anchor'] != anchor, 'can_anchor is not popular, can_bundle and priced above 0'))


def _model_rules(df):
    defaults = int(df['is_default'].sum())
    problems = [] if df.empty or defaults == 1 else [f'expected exactly one default model, found {defaults}']
    return (problems + _count(df['label'].duplicated(), 'two models share a label')
            + _count(df['position'].duplicated(), 'two models share a position')
            + ([] if df.empty or df['position'].max() == len(df) else ['position is not 1..n without gaps']))


def _recommendation_rules(df):
    return (_count(df.duplicated(['user_id', 'model', 'item_id']), 'a game appears twice in one list')
            + _gapless(df, ['user_id', 'model'], 'rank', 'lists')
            + _count(df['because_item_id'].notna() & ~df['reason_type'].isin(BECAUSE_REASONS),
                     f'because_item_id is set for a reason other than {list(BECAUSE_REASONS)}'))


BUNDLE_KEY = ['user_id', 'model', 'bundle_rank']


def _bundle_rules(df):
    """Rows are bundle games; the per-bundle checks run on one row per bundle. Money checks allow cent rounding."""
    groups = df.groupby(BUNDLE_KEY, dropna=False)
    varies = groups[list(BUNDLE_COLUMNS)].nunique(dropna=False).gt(1)
    problems = [f'{column} differs between the rows of one bundle ({int(n)} bundles)'
                for column, n in varies.sum().items() if n]
    one = df.drop_duplicates(BUNDLE_KEY).set_index(BUNDLE_KEY)
    sums = groups['list_price'].sum().reindex(one.index)
    sizes = groups.size().reindex(one.index)
    price, total, low, high = one['bundle_price'], one['list_total'], one['budget_low'], one['budget_high']
    inside = (price >= low - MONEY_TOLERANCE) & (price <= high + MONEY_TOLERANCE)
    per_bundle = [
        ((sizes < BUNDLE_SIZE[0]) | (sizes > BUNDLE_SIZE[1]), f'a bundle without {BUNDLE_SIZE[0]}-{BUNDLE_SIZE[1]} games'),
        ((sums - total).abs() > MONEY_TOLERANCE, "list_total is not the sum of the bundle's list_price"),
        (price > total + MONEY_TOLERANCE, 'bundle_price is above list_total'),
        ((price - (total * (1 - one['discount'])).round(2)).abs() > MONEY_TOLERANCE,
         'bundle_price is not list_total less the discount'),
        (low > high, 'budget_low is above budget_high'),
        (~one['budget_widened'].astype(bool) & ~inside,
         'bundle_price is outside the budget band but budget_widened is false'),
    ]
    for mask, message in per_bundle:
        problems += _count(mask, message, unit='bundles')
    return (problems
            + _gapless(df, BUNDLE_KEY, 'position', 'bundles')
            + _gapless(one.reset_index(), ['user_id', 'model'], 'bundle_rank', 'player bundle lists')
            + _count(df.duplicated(['user_id', 'model', 'item_id']), "a game appears twice in one player's bundles")
            + _count(df['because_item_id'].notna() & ~df['reason_type'].isin(BECAUSE_REASONS),
                     f'because_item_id is set for a reason other than {list(BECAUSE_REASONS)}'))


def _metric_rules(df):
    def not_json_object(text):
        try:
            return not isinstance(json.loads(text), dict)
        except ValueError:
            return True
    both = df['hit_rate'].notna() & df['ndcg'].notna()
    shares = df[['popular_share', 'mid_share', 'little_known_share']]
    known = shares.notna().all(axis=1)
    return (_count(df['params'].map(not_json_object), 'params is not a JSON object')
            + _count((df['answers'] == 0) != df['hit_rate'].isna(), 'hit_rate must be null exactly when answers is 0')
            + _count((df['answers'] == 0) != df['ndcg'].isna(), 'ndcg must be null exactly when answers is 0')
            + _count(both & (df['ndcg'] > df['hit_rate'] + 1e-9), 'ndcg is above hit_rate')
            + _count(known & ((shares.sum(axis=1) - 1).abs() > SHARE_TOLERANCE),
                     'popular_share, mid_share and little_known_share do not add up to 1')
            + _count(~known & shares.notna().any(axis=1), 'the three band shares must be all known or all null'))


def _run_settings_rules(df):
    problems = [] if len(df) == 1 else [f'expected one row, found {len(df)}']
    for name in ['user_tier', 'eval_group', 'popularity_band']:
        problems += _count(df[f'{name}_low'] >= df[f'{name}_high'], f'{name}_low is not below {name}_high')
    return problems + _count(df['eval_group_low'] <= df['min_split_played_games'] - 2,
                             'eval_group_low must be above the smallest training history (min_split_played_games - 2)')


ROW_RULES = {
    'player_profile': _profile_rules,
    'player_library': _library_rules,
    'games': _games_rules,
    'models': _model_rules,
    'recommendations': _recommendation_rules,
    'bundles': _bundle_rules,
    'metrics': _metric_rules,
    'run_settings': _run_settings_rules,
}


def validate_table(name: str, table: pa.Table) -> list[str]:
    """Problems with one table, each prefixed with the table name; empty if it is valid."""
    if name not in ALL_TABLES:
        return [f'{name}: not a contract table (known: {", ".join(ALL_TABLES)})']
    spec, actual = ALL_TABLES[name], {f.name: f.type for f in table.schema}
    problems = []
    missing = [c for c in spec.column_names if c not in actual]
    extra = [c for c in actual if c not in spec.column_names]
    if missing:
        problems.append(f'missing columns {missing}')
    if extra:
        problems.append(f'columns not in the contract {extra}')
    for col in spec.columns:
        if col.name not in actual:
            continue
        if not _type_ok(col.type, actual[col.name]):
            problems.append(f'{col.name}: type {actual[col.name]}, expected {col.type}')
        else:
            problems += [f'{col.name}: {p}' for p in _check_column(col, table.column(col.name))]
    if not problems:  # key and row rules need well-formed columns
        df = to_frame(table)
        duplicates = int(df.duplicated(list(spec.key)).sum())
        if duplicates:
            problems.append(f'{duplicates} duplicate keys {list(spec.key)}')
        problems += ROW_RULES.get(name, lambda _: [])(df)
    return [f'{name}: {p}' for p in problems]


# ---------------------------------------------------------------------------
# All tables together

def _cross_table_problems(frames):
    problems = []
    if 'player_profile' in frames:
        known = set(frames['player_profile']['user_id'])
        for name in ['player_library', 'player_genres', 'recommendations', 'bundles', 'player_segments']:
            if name in frames:
                n = int((~frames[name]['user_id'].isin(known)).sum())
                if n:
                    problems.append(f'{name}: {n} rows for players not in player_profile')
    games = frames.get('games')
    picked = []   # (table, rows with user_id, item_id) of recommended games
    because = []  # (table, user_id, item_id) of the owned games the reasons point to
    for name in ['recommendations', 'bundles']:
        if name in frames:
            rows = frames[name]
            picked.append((name, rows[['user_id', 'item_id']]))
            because.append((name, rows.loc[rows['because_item_id'].notna(), ['user_id', 'because_item_id']].rename(
                columns={'because_item_id': 'item_id'})))
    if games is not None:
        by_id = games.set_index('item_id')
        if 'player_library' in frames:
            n = int((~frames['player_library']['item_id'].isin(by_id.index)).sum())
            if n:
                problems.append(f'player_library: {n} rows for games not in games')
        for name, pointers in because:
            n = int((~pointers['item_id'].isin(by_id.index)).sum())
            if n:
                problems.append(f'{name}: {n} because_item_id values not in games')
        for name, pairs in picked:
            known = pairs['item_id'].isin(by_id.index)
            if (~known).sum():
                problems.append(f'{name}: {int((~known).sum())} games not in games')
            flags = by_id['can_recommend'].reindex(pairs['item_id'][known])
            if (~flags.astype(bool)).sum():
                problems.append(f'{name}: {int((~flags.astype(bool)).sum())} games that cannot be recommended')
        if 'bundles' in frames:
            problems += [f'bundles: {p}' for p in _bundle_game_problems(frames['bundles'], by_id)]
    if 'player_library' in frames:
        library = frames['player_library']
        owned = pd.MultiIndex.from_frame(library[['user_id', 'item_id']])
        for name, pairs in picked:
            n = int(pd.MultiIndex.from_frame(pairs[['user_id', 'item_id']]).isin(owned).sum())
            if n:
                problems.append(f'{name}: {n} recommended games the player already owns')
        for name, pointers in because:
            n = int((~pd.MultiIndex.from_frame(pointers).isin(owned)).sum()) if len(pointers) else 0
            if n:
                problems.append(f'{name}: {n} because_item_id values the player does not own')
        if 'player_profile' in frames:
            counts = (library.assign(_played=library['play_status'] == 'played',
                                     _unplayed=library['play_status'] == 'unplayed')
                      .groupby('user_id').agg(owned=('item_id', 'size'), played=('_played', 'sum'),
                                              unplayed=('_unplayed', 'sum')))
            profile = frames['player_profile'].set_index('user_id').reindex(counts.index)
            n = int(((profile['library_owned_games'] != counts['owned'])
                     | (profile['library_played_games'] != counts['played'])
                     | (profile['library_unplayed_games'] != counts['unplayed'])).sum())
            if n:
                problems.append(f'player_library: library counts differ from player_profile for {n} players')
    if 'player_segments' in frames and 'segments' in frames:
        unknown = sorted(set(frames['player_segments']['segment']) - set(frames['segments']['segment']))
        if unknown:
            problems.append(f'player_segments: groups not in segments {unknown[:5]}')
    if games is not None and 'co_play_rules' in frames:
        rules = frames['co_play_rules']
        n = int((~(rules['antecedent_item_id'].isin(by_id.index) & rules['consequent_item_id'].isin(by_id.index))).sum())
        if n:
            problems.append(f'co_play_rules: {n} rules with games not in games')
    models = frames.get('models')
    if models is not None and not models.empty:
        known = set(models['model'])
        for name in ['recommendations', 'bundles', 'metrics']:
            if name in frames:
                unknown = sorted(set(frames[name]['model']) - known)
                if unknown:
                    problems.append(f'{name}: models not in models {unknown[:5]}')
    if 'run_settings' in frames and len(frames['run_settings']) == 1:
        problems += _settings_problems(run_settings(frames['run_settings']), frames)
    return problems


def _bundle_game_problems(bundles, by_id):
    """Bundle games against games (indexed by item_id): bundleable, priced as in games, a well-known anchor."""
    rows = bundles[bundles['item_id'].isin(by_id.index)]
    info = by_id.reindex(rows['item_id'])
    prices = info['list_price'].where(info['can_price'].astype(bool)).to_numpy(dtype=float)
    anchors = (rows['position'] == 1).to_numpy()
    return (_count(~info['can_bundle'].astype(bool), 'games that cannot be bundled (can_bundle)')
            + _count(np.isnan(prices), 'games without a known price')
            + _count(np.abs(prices - rows['list_price'].to_numpy(dtype=float)) > MONEY_TOLERANCE,
                     'list_price differs from games')
            + _count(anchors & ~info['can_anchor'].astype(bool).to_numpy(),
                     'the game at position 1 is not an anchor (can_anchor)'))


def _settings_problems(settings, frames):
    """Labels that do not follow the run's edges, and metrics from another run."""
    problems = []
    groups = settings.eval_groups
    if 'player_profile' in frames:
        profile = frames['player_profile']
        expected = user_tiers(profile['library_owned_games'], profile['library_played_games'], *settings.tier_edges)
        problems += [f'player_profile: {p}' for p in _count(
            profile['user_tier'].to_numpy() != expected, f'user_tier does not follow user tier edges {settings.tier_edges}')]
        problems += [f'player_profile: {p}' for p in _count(
            profile['eval_group'].notna() & ~profile['eval_group'].isin(groups),
            f'eval_group is not one of {list(groups)} (from run_settings)')]
    if 'games' in frames:
        games = frames['games']
        expected = popularity_bands(games['train_players'], *settings.popularity_band_edges)
        problems += [f'games: {p}' for p in _count(
            games['popularity_band'].to_numpy() != expected,
            f'popularity_band does not follow popularity band edges {settings.popularity_band_edges}')]
    if 'metrics' in frames:
        metrics = frames['metrics']
        problems += [f'metrics: {p}' for p in _count(
            ~metrics['eval_group'].isin([ALL_PLAYERS, *groups]),
            f'eval_group is not one of {[ALL_PLAYERS, *groups]} (from run_settings)')]
        problems += [f'metrics: {p}' for p in _count(
            metrics['run_id'] != settings.run_id, f'run_id is not the run in run_settings ({settings.run_id})')]
    return problems


def validate_tables(tables: dict) -> dict:
    """Problems per table name for a dict of name -> pyarrow Table, plus 'cross-table'."""
    result = {name: validate_table(name, table) for name, table in tables.items()}
    frames = {name: to_frame(table) for name, table in tables.items() if name in ALL_TABLES and not result[name]}
    result['cross-table'] = _cross_table_problems(frames)
    return result


def table_path(folder, name) -> Path:
    return Path(folder) / f'{name}.parquet'


def validate_folder(folder=None) -> dict:
    """Problems per table for a data folder (the configured one by default). A missing table is a problem, except an
    optional one; those are listed only when they are there."""
    folder = Path(folder) if folder is not None else data_dir()
    tables, result = {}, {}
    for name in ALL_TABLES:
        path = table_path(folder, name)
        if path.is_file():
            tables[name] = pq.read_table(path)
        elif name in TABLES:
            result[name] = [f'{name}: missing file {path}']
    result.update(validate_tables(tables))
    return {name: result[name] for name in [*ALL_TABLES, 'cross-table'] if name in result}


def read_table(folder, name, validate=True) -> pd.DataFrame:
    """One contract table as pandas; raises ContractError if it breaks the contract."""
    table = pq.read_table(table_path(folder, name))
    if validate:
        problems = validate_table(name, table)
        if problems:
            raise ContractError(problems)
    return to_frame(table)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    folder = Path(argv[0]) if argv else data_dir()
    result = validate_folder(folder)
    print(f'Checking {folder}')
    for name, problems in result.items():
        print(f'  {"OK  " if not problems else "FAIL"} {name}')
        for problem in problems:
            print(f'       {problem}')
    return 0 if not any(result.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
