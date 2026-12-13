"""Export the web app's tables from one finished pipeline run.

Reads a run folder (normally a copy of the frozen run) with pandas and pyarrow
and writes the tables of the data contract (``app/contract.py``,
``docs/data_contract.md``) into one folder that the app reads. No Spark or Java
is needed, so anyone with a copy of the run folder can run it:

    python -m app.export path/to/<run_id> --out data/app_export

What it does:

- reads only training-safe tables plus the full library for display (see
  ``SOURCES``); never ``heldout_targets`` or review text;
- keeps a demo sample of players (``--players-per-tier``, default 200, the same
  players for the same ``--seed``) in every player table, or everyone with
  ``--all-players``;
- replaces Steam usernames with salted hashes (``app.contract.anonymize_user_id``;
  salt from ``STEAM_APP_USER_ID_SALT`` or the fixed default);
- reads Track B's ``models/chosen_models.json`` (the models the app offers,
  their labels and the default) into ``models``, and their lists in
  ``models/recommendations/`` into ``recommendations`` (top 20, demo players
  only, with ``reason_text`` built from ``reason_type`` and
  ``because_item_id``);
- reads Track A's bundles in ``models/bundles/`` (one row per bundle game)
  into ``bundles``: demo players, chosen models, ``reason_text`` from the same
  templates; ``bundles_summary.json`` is not read;
- writes ``metrics`` from the harness results in ``evaluation/`` for those
  models, validation and test;
- writes empty tables, with a note, for whatever the run does not have yet
  (an older run without ``models/``, ``models/bundles/`` or ``evaluation/``);
- writes the optional tables of the Insights page when the run has their source:
  ``models/segments/`` (``players.parquet``, ``profiles.csv``),
  ``models/bundle_rules/`` and ``reports/stage_runtimes.json``;
- records the run's settings in ``run_settings``, so the app's tier, group and
  band labels match the run;
- validates every table against the contract before writing anything.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from app.contract import (ALL_TABLES, BECAUSE_REASONS, GENRE_SCORE_RANGE, SPLITS, TABLES, anonymize_user_id,  # noqa: E402
                          arrow_schema, table_path, validate_folder, validate_tables)
from app.settings import (DATA_DIR_ENV, DEFAULT_USER_ID_SALT, MOCK_DATA_DIR, USER_ID_SALT_ENV,  # noqa: E402
                          user_id_salt)

DEFAULT_OUT = Path('data/app_export')
DEFAULT_PLAYERS_PER_TIER = 200
DEFAULT_SEED = 42
REPORT = 'reports/03_user_cleaning.json'  # written when cleaning step 3 finishes; holds the run's settings
EVALUATION = 'evaluation'                 # harness results, <model>__<split>.json (optional)
CHOSEN_MODELS = 'models/chosen_models.json'  # Track B: the models the app offers (optional)
RECOMMENDATIONS = 'models/recommendations'   # Track B: lists for every player, raw user IDs (optional)
BUNDLES = 'models/bundles'                   # Track A: one row per bundle game, raw user IDs (optional)
SEGMENTS = 'models/segments'                 # models/09: players.parquet, profiles.csv (optional)
RULES = 'models/bundle_rules'                # FP-Growth rules (optional)
RUNTIMES = 'reports/stage_runtimes.json'     # tools/time_stages.py (optional)
TOP_K = 20                                   # games per list the app shows

# The Parquet folders read from the run, and the columns used from each.
SOURCES = {
    'games/game_groups': ['game_group_id', 'name', 'genres_clean', 'tags', 'list_price', 'can_price', 'is_free',
                          'can_recommend', 'can_bundle'],
    'features/game_popularity': ['item_id', 'train_players', 'popularity_band', 'can_anchor'],
    'features/user_tiers': ['user_id', 'library_owned_games', 'library_played_games', 'library_user_tier',
                            'eval_group'],
    'features/game_interactions_full': ['user_id', 'item_id', 'playtime_min', 'play_status'],
    'features/preference_signals': ['user_id', 'item_id', 'preference_label'],
    'features/user_genre_scores': ['user_id', 'genre', 'played_games', 'exposure_score', 'satisfaction_score',
                                   'exposure_weight'],  # exposure_weight: main genre only, not exported
}
OPTIONAL_SOURCES = {
    RECOMMENDATIONS: ['user_id', 'model', 'rank', 'item_id', 'score', 'reason_type', 'because_item_id'],
    # every column of models/bundles.py OUTPUT_COLUMNS except anchor_item_id (= the game at position 1)
    BUNDLES: ['user_id', 'model', 'bundle_rank', 'position', 'item_id', 'list_price', 'reason_type', 'because_item_id',
              'list_total', 'bundle_price', 'discount', 'budget_low', 'budget_high', 'budget_source',
              'budget_widened', 'bundle_reason'],
}
SETTINGS_KEYS = ('mode', 'user_tier_edges', 'eval_group_edges', 'popularity_band_edges', 'min_split_played_games',
                 'genre_score_clip')


class ExportError(Exception):
    """The run folder or output folder cannot be used; the message says why."""


# ---------------------------------------------------------------------------
# Reading the run

def check_run(run_dir: Path) -> dict:
    """The run's settings from its step-3 report; raises ExportError if the run is incomplete."""
    if not run_dir.is_dir():
        raise ExportError(f'Run folder not found: {run_dir}')
    missing = [name for name in [REPORT, *SOURCES] if not (run_dir / name).exists()]
    if missing:
        raise ExportError(f'{run_dir} is not a finished run (cleaning steps 1-3); missing: {", ".join(missing)}')
    report = json.loads((run_dir / REPORT).read_text(encoding='utf-8'))
    params = report.get('parameters') or {}
    absent = [key for key in SETTINGS_KEYS if key not in params]
    if absent:
        raise ExportError(f'{REPORT} has no parameters {absent}; rerun cleaning step 3 with the current code')
    for key in ['user_tier_edges', 'eval_group_edges', 'popularity_band_edges']:
        value = params[key]
        if not (isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value)):
            raise ExportError(f'{REPORT}: {key} must be two integers, got {value!r}')
    if tuple(params['genre_score_clip']) != GENRE_SCORE_RANGE:
        raise ExportError(f'The run clips genre scores to {params["genre_score_clip"]}, the contract to '
                          f'{list(GENRE_SCORE_RANGE)}: update GENRE_SCORE_RANGE in app/contract.py first')
    return {'run_id': str(report.get('run_id') or run_dir.name), **{key: params[key] for key in SETTINGS_KEYS}}


def read_source(run_dir: Path, name: str, users=None) -> pd.DataFrame:
    """SOURCES (or OPTIONAL_SOURCES) columns of one Parquet folder, optionally only rows of `users` (raw IDs).

    pyarrow skips Spark's _SUCCESS and .crc files.
    """
    dataset = ds.dataset(run_dir / name, format='parquet')
    columns = SOURCES[name] if name in SOURCES else OPTIONAL_SOURCES[name]
    missing = [c for c in columns if c not in dataset.schema.names]
    if missing:
        raise ExportError(f'{name} has no columns {missing}: the pipeline changed; update app/export.py')
    row_filter = None if users is None else ds.field('user_id').isin(pa.array(list(users), pa.string()))
    return dataset.to_table(columns=columns, filter=row_filter).to_pandas()


def demo_players(tiers: pd.DataFrame, per_tier: int | None, seed: int) -> pd.DataFrame:
    """Up to `per_tier` random players of every library tier (all players when None); same seed, same players."""
    if tiers['user_id'].isna().any():
        raise ExportError('features/user_tiers has a null user_id')
    tiers = tiers.sort_values('user_id', ignore_index=True)
    if per_tier is None:
        return tiers
    shuffled = tiers.sample(frac=1.0, random_state=seed)
    return shuffled.groupby('library_user_tier', sort=False).head(per_tier).sort_values('user_id', ignore_index=True)


def anonymizer(raw_ids, salt: str) -> dict:
    """raw user_id -> anonymized ID; raises ExportError if two players would share an ID."""
    ids = {raw: anonymize_user_id(raw, salt) for raw in raw_ids}
    if len(set(ids.values())) != len(ids):
        raise ExportError('Two players got the same anonymized ID; set another salt in ' + USER_ID_SALT_ENV)
    return ids


def as_list(values) -> list:
    return [] if values is None else [str(v) for v in values]


def read_chosen_models(run_dir: Path, run_id: str) -> pd.DataFrame | None:
    """The models table from Track B's chosen_models.json, in its order; None when the run has no such file."""
    path = run_dir / CHOSEN_MODELS
    if not path.is_file():
        return None
    try:
        chosen = json.loads(path.read_text(encoding='utf-8'))
        entries = chosen['models']
        models = pd.DataFrame({
            'model': [str(e['model']) for e in entries],
            'label': [str(e['label']) for e in entries],
            'is_default': [bool(e.get('default', False)) for e in entries],
            'position': pd.Series(range(1, len(entries) + 1), dtype='int64'),
        })
    except (ValueError, KeyError, TypeError) as error:
        raise ExportError(f'{CHOSEN_MODELS} is not a list of models with model and label: {error!r}') from error
    if chosen.get('run_id') not in (None, run_id):
        raise ExportError(f'{CHOSEN_MODELS} is for run {chosen["run_id"]}, not {run_id}')
    if models.empty:
        raise ExportError(f'{CHOSEN_MODELS} lists no models')
    return models


def main_genres(genres: pd.DataFrame) -> pd.Series:
    """user_id -> most-played taste genre: largest exposure_weight among genres with played_games > 0, ties by name.

    A pandas copy of evaluation/harness.py main_genres, which genre_popularity uses to pick
    the genre_match games (tests/test_app_export.py checks that both agree).
    """
    played = genres[genres['played_games'] > 0]
    ordered = played.sort_values(['user_id', 'exposure_weight', 'genre'], ascending=[True, False, True])
    return ordered.drop_duplicates('user_id').set_index('user_id')['genre']


def reason_texts(recs: pd.DataFrame, names: pd.Series, main_genre: pd.Series) -> list:
    """One sentence per recommendation from reason_type, the because game's name and the player's main genre."""
    texts = []
    for reason, because, user in zip(recs['reason_type'], recs['because_item_id'], recs['user_id']):
        game = None if pd.isna(because) else names.get(because)
        if reason == 'similar_players':
            text = f'Because you played {game}' if game else 'Players with libraries like yours play this'
        elif reason == 'hidden_gem':
            text = (f'A lesser-known game, because you played {game}' if game
                    else 'A lesser-known game players like you enjoy')
        elif reason == 'genre_match':
            genre = main_genre.get(user)
            text = (f'A top game in {genre}, your most-played genre' if genre
                    else 'A top game in your favourite genres')
        else:  # popular: popularity is counted over the dataset's training players, not all of Steam
            text = 'One of the most-played games among players in our data'
        texts.append(text)
    return texts


# ---------------------------------------------------------------------------
# Building the tables (pandas frames with the contract's columns)

def player_tables(run_dir: Path, players: pd.DataFrame, ids: dict) -> dict:
    users = set(players['user_id'])
    library = read_source(run_dir, 'features/game_interactions_full', users)
    labels = read_source(run_dir, 'features/preference_signals', users)
    library = library.merge(labels, on=['user_id', 'item_id'], how='left', validate='one_to_one')
    library['playtime_min'] = library['playtime_min'].astype('Int64')

    unplayed = library[library['play_status'] == 'unplayed'].groupby('user_id').size()
    owned = players['library_owned_games'].astype('int64')
    profile = pd.DataFrame({
        'user_id': players['user_id'],
        'user_tier': players['library_user_tier'],
        'library_owned_games': owned,
        'library_played_games': players['library_played_games'].astype('int64'),
        'library_unplayed_games': players['user_id'].map(unplayed).fillna(0).astype('int64'),
        'eval_group': players['eval_group'],
    })
    profile['backlog_share'] = profile['library_unplayed_games'] / owned.where(owned > 0)

    genres = read_source(run_dir, 'features/user_genre_scores', users).astype({'played_games': 'int64'})

    frames = {'player_profile': profile, 'player_library': library, 'player_genres': genres}
    for name, frame in frames.items():
        frame['user_id'] = frame['user_id'].map(ids)
    keys = {'player_profile': ['user_id'], 'player_library': ['user_id', 'item_id'],
            'player_genres': ['user_id', 'genre']}
    return {name: frame.sort_values(keys[name], ignore_index=True) for name, frame in frames.items()}


def games_table(run_dir: Path) -> pd.DataFrame:
    groups = read_source(run_dir, 'games/game_groups').rename(columns={'game_group_id': 'item_id'})
    popularity = read_source(run_dir, 'features/game_popularity')
    games = groups.merge(popularity, on='item_id', how='left', validate='one_to_one')
    if games['train_players'].isna().any():
        raise ExportError('features/game_popularity has no row for some game groups')
    games['train_players'] = games['train_players'].astype('int64')
    for column in ['genres_clean', 'tags']:
        games[column] = games[column].map(as_list)
    return games.sort_values('item_id', key=lambda s: s.str.zfill(12), ignore_index=True)


def recommendations_table(run_dir: Path, ids: dict, models: pd.DataFrame | None, frames: dict
                          ) -> tuple[pd.DataFrame | None, list]:
    """Track B's lists for the demo players and chosen models, anonymized, with reason_text; notes.

    `ids` maps the demo players' raw IDs to anonymized ones; `frames` holds the
    player tables and games already built. A because_item_id the player does not
    own, or that has no name in games, is set to null (the generic sentence is
    shown instead). An owned game in a list is not removed: the contract check
    fails the export, because the list itself is wrong.
    """
    if models is None:
        return None, [f'no {CHOSEN_MODELS}: models and recommendations are empty']
    if not (run_dir / RECOMMENDATIONS).is_dir():
        return None, [f'no {RECOMMENDATIONS}/: recommendations is empty']
    notes = []
    recs = read_source(run_dir, RECOMMENDATIONS, set(ids))
    chosen = set(models['model'])
    other = sorted(set(recs['model']) - chosen)
    if other:
        notes.append(f'left out lists of models not in {CHOSEN_MODELS}: {", ".join(other)}')
    recs = recs[recs['model'].isin(chosen) & (recs['rank'] <= TOP_K)].copy()
    recs['user_id'] = recs['user_id'].map(ids)
    recs = recs.astype({'rank': 'int64', 'score': 'float64'})

    names = game_names(frames)
    notes += clean_because(recs, names, frames['player_library'])
    recs['reason_text'] = reason_texts(recs, names, main_genres(frames['player_genres']))

    players = len(ids)
    for model, default in zip(models['model'], models['is_default']):
        covered = recs.loc[recs['model'] == model, 'user_id'].nunique()
        if covered < players:
            notes.append(f'{model}: {players - covered} of {players} demo players have no list '
                         + ('(the default model: nothing to fall back to)' if default
                            else '(the app shows the default model instead)'))
    return recs.sort_values(['user_id', 'model', 'rank'], ignore_index=True), notes


def game_names(frames: dict) -> pd.Series:
    return frames['games'].set_index('item_id')['name'].dropna()


def clean_because(rows: pd.DataFrame, names: pd.Series, library: pd.DataFrame, what: str = '') -> list:
    """Set because_item_id to null in place where the player does not own it, it has no name, or the reason
    is not an ALS reason (those rows get the generic sentence); returns a note when any was nulled."""
    owned = pd.MultiIndex.from_frame(library[['user_id', 'item_id']])
    pointer = rows['because_item_id'].notna()
    good = (pd.MultiIndex.from_arrays([rows['user_id'], rows['because_item_id']]).isin(owned)
            & rows['because_item_id'].isin(names.index) & rows['reason_type'].isin(BECAUSE_REASONS))
    bad = pointer & ~good
    rows['because_item_id'] = rows['because_item_id'].where(good, None)
    if not bad.any():
        return []
    return [f'{what}set {int(bad.sum())} because_item_id values to null (not owned, unnamed, or not an ALS '
            'reason); those rows get the generic sentence']


def bundles_table(run_dir: Path, ids: dict, models: pd.DataFrame | None, frames: dict
                  ) -> tuple[pd.DataFrame | None, list]:
    """Track A's bundles for the demo players (and chosen models, when there are any), anonymized, with
    reason_text; notes. anchor_item_id is not read: the game at position 1 is the anchor. A bundle holding
    an owned game is not repaired: the contract check fails the export.
    """
    if not (run_dir / BUNDLES).is_dir():
        return None, [f'no {BUNDLES}/: bundles is empty']
    notes = []
    rows = read_source(run_dir, BUNDLES, set(ids))
    if models is not None:
        chosen = set(models['model'])
        other = sorted(set(rows['model']) - chosen)
        if other:
            notes.append(f'left out bundles of models not in {CHOSEN_MODELS}: {", ".join(other)}')
        rows = rows[rows['model'].isin(chosen)]
    rows = rows.copy()
    rows['user_id'] = rows['user_id'].map(ids)
    rows = rows.astype({'bundle_rank': 'int64', 'position': 'int64', 'budget_widened': 'bool',
                        **{c: 'float64' for c in ['list_price', 'list_total', 'bundle_price', 'discount',
                                                  'budget_low', 'budget_high']}})
    rows['bundle_reason'] = rows['bundle_reason'].astype(object).where(rows['bundle_reason'].notna(), None)
    rows['because_item_id'] = rows['because_item_id'].astype(object)
    names = game_names(frames)
    notes += clean_because(rows, names, frames['player_library'], 'bundles: ')
    rows['reason_text'] = reason_texts(rows, names, main_genres(frames['player_genres']))
    players = len(ids)
    for model in sorted(set(rows['model'])):
        covered = rows.loc[rows['model'] == model, 'user_id'].nunique()
        if covered < players:
            notes.append(f'bundles: {model} has bundles for {covered} of {players} demo players')
    return rows.sort_values(['user_id', 'model', 'bundle_rank', 'position'], ignore_index=True), notes


def metrics_table(run_dir: Path, run_id: str, models: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list]:
    """One row per (model, split, answer set, group, K) from the harness results; notes on what was skipped.

    With `models` (from chosen_models.json), only <model>__<split>.json of those
    models, validation and test; without, every result in evaluation/ (older runs).
    """
    rows, notes = [], []
    if models is None:
        paths = sorted((run_dir / EVALUATION).glob('*.json'))
    else:
        paths = []
        for model in models['model']:
            for split in SPLITS:
                path = run_dir / EVALUATION / f'{model}__{split}.json'
                if path.is_file():
                    paths.append(path)
                else:
                    notes.append(f'no {EVALUATION}/{path.name}: metrics has no {split} rows for {model}')
    for path in paths:
        result = json.loads(path.read_text(encoding='utf-8'))
        if not result.get('split_on_merged_ids'):
            notes.append(f'skipped {path.name}: the harness marks it not reportable (split before twins were merged)')
            continue
        params = json.dumps(result.get('params') or {}, sort_keys=True)
        no_group = 0
        for m in result['metrics']:
            if m['players'] is None:
                no_group += 1
                continue
            for k in result['ks']:
                beyond = result['beyond_accuracy'][f'@{k}']
                rows.append({'run_id': run_id, 'model': result['model'], 'params': params, 'split': result['split'],
                             'answer_set': m['answer_set'], 'eval_group': m['players'], 'answers': m['answers'],
                             'k': k, 'hit_rate': m[f'hit@{k}'], 'ndcg': m[f'ndcg@{k}'],
                             'catalog_coverage': beyond['catalog_coverage'], 'popular_share': beyond['popular_share'],
                             'mid_share': beyond['mid_share'], 'little_known_share': beyond['little_known_share'],
                             'novelty_bits': beyond['novelty_bits']})
        if no_group:
            notes.append(f'{path.name}: left out {no_group} rows for answers without an evaluation group')
    columns = TABLES['metrics'].column_names
    return (pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)), notes


def segment_tables(run_dir: Path, ids: dict) -> tuple[dict, list]:
    """player_segments (demo players, anonymized) and segments (every player of the run); notes."""
    players_path, profiles_path = run_dir / SEGMENTS / 'players.parquet', run_dir / SEGMENTS / 'profiles.csv'
    if not (players_path.is_file() and profiles_path.is_file()):
        return {}, [f'no {SEGMENTS}/ (players.parquet, profiles.csv): the Insights page has no player groups']
    players = pd.read_parquet(players_path, columns=['user_id', 'segment', 'segment_name'])
    profiles = pd.read_csv(profiles_path).set_index('segment')
    sizes = players.groupby(['segment', 'segment_name']).size().rename('players').reset_index()
    genre_cols = [c for c in profiles.columns if c.startswith('genre_')]
    overall = (profiles[genre_cols].mul(profiles['players'], axis=0)).sum() / profiles['players'].sum()

    def top_genres(segment):
        if segment not in profiles.index:
            return []
        lift = (profiles.loc[segment, genre_cols].astype(float) / overall[overall > 0]).dropna()
        return [c.removeprefix('genre_').replace('_', ' ') for c in lift[lift >= 1.1].nlargest(3).index]

    stats = ['library_games', 'hours', 'backlog_share', 'top_game_share']
    table = sizes.join(profiles[stats], on='segment').astype({c: 'float64' for c in stats})
    table['top_genres'] = table['segment'].map(top_genres)
    demo = players[players['user_id'].isin(ids)]
    return {'segments': table.sort_values(['players', 'segment'], ascending=[False, True], ignore_index=True),
            'player_segments': pd.DataFrame({'user_id': demo['user_id'].map(ids), 'segment': demo['segment']})
            .sort_values('user_id', ignore_index=True)}, []


def rules_table(run_dir: Path) -> tuple[dict, list]:
    if not (run_dir / RULES).is_dir():
        return {}, [f'no {RULES}/: the Insights page has no co-play patterns']
    rules = pd.read_parquet(run_dir / RULES, columns=ALL_TABLES['co_play_rules'].column_names)
    return {'co_play_rules': rules.sort_values(['lift', 'antecedent_item_id', 'consequent_item_id'],
                                               ascending=[False, True, True], ignore_index=True)}, []


def runtimes_table(run_dir: Path) -> tuple[dict, list]:
    path = run_dir / RUNTIMES
    if not path.is_file():
        return {}, [f'no {RUNTIMES}: the Insights page has no run times (tools/time_stages.py measures them)']
    stages = pd.DataFrame(json.loads(path.read_text(encoding='utf-8'))['stages'])
    return {'stage_runtimes': stages.rename(columns={'run_id': 'timed_run_id'}).assign(
        position=range(1, len(stages) + 1), note=stages.get('note'), seconds=lambda d: d['seconds'].astype('float64'))}, []


def run_settings_table(settings: dict, per_tier: int | None, exported_at: str) -> pd.DataFrame:
    (tier_low, tier_high), (group_low, group_high), (band_low, band_high) = (
        settings['user_tier_edges'], settings['eval_group_edges'], settings['popularity_band_edges'])
    return pd.DataFrame([{
        'run_id': settings['run_id'], 'mode': settings['mode'], 'user_tier_low': tier_low,
        'user_tier_high': tier_high, 'min_split_played_games': settings['min_split_played_games'],
        'eval_group_low': group_low, 'eval_group_high': group_high, 'popularity_band_low': band_low,
        'popularity_band_high': band_high, 'demo_players_per_tier': per_tier, 'exported_at': exported_at,
    }]).astype({'demo_players_per_tier': 'Int64'})


def to_arrow(name: str, frame: pd.DataFrame | None) -> pa.Table:
    schema = arrow_schema(name)
    if frame is None or frame.empty:
        return schema.empty_table()
    return pa.Table.from_pandas(frame[schema.names], schema=schema, preserve_index=False).replace_schema_metadata(None)


# ---------------------------------------------------------------------------
# Writing

def check_out_dir(out_dir: Path, run_dir: Path, overwrite: bool) -> None:
    out, run = out_dir.resolve(), run_dir.resolve()
    if out == run or run in out.parents:
        raise ExportError('--out must be outside the run folder')
    if out == MOCK_DATA_DIR.resolve():
        raise ExportError('--out must not be app/mock_data (the committed mock data)')
    if not out.exists():
        return
    if not out.is_dir():
        raise ExportError(f'--out is a file, not a folder: {out}')
    tables = {table_path(out, name).name for name in ALL_TABLES}
    entries = sorted(p.name for p in out.iterdir())
    foreign = [name for name in entries if name not in tables]
    if foreign:
        raise ExportError(f'{out} holds files that are not app tables ({", ".join(foreign[:5])}); '
                          'choose a new or empty folder')
    if entries and not overwrite:
        raise ExportError(f'{out} already holds an export; pass --overwrite to replace it')


def export_run(run_dir, out_dir=DEFAULT_OUT, players_per_tier: int | None = DEFAULT_PLAYERS_PER_TIER,
               seed: int = DEFAULT_SEED, overwrite: bool = False, salt: str | None = None,
               exported_at: str | None = None) -> dict:
    """Export one run; returns a summary. Raises ExportError (bad input) or ValueError (tables break the contract).

    A relative `out_dir` is taken from the repository root, as STEAM_APP_DATA_DIR
    is. `players_per_tier` None exports every player.
    """
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    if players_per_tier is not None and players_per_tier < 1:
        raise ExportError('--players-per-tier must be at least 1')
    settings = check_run(run_dir)
    check_out_dir(out_dir, run_dir, overwrite)
    salt = user_id_salt() if salt is None else salt
    exported_at = exported_at or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

    tiers = read_source(run_dir, 'features/user_tiers')
    players = demo_players(tiers, players_per_tier, seed)
    ids = anonymizer(players['user_id'], salt)
    frames = player_tables(run_dir, players, ids)
    frames['games'] = games_table(run_dir)
    frames['models'] = read_chosen_models(run_dir, settings['run_id'])
    frames['recommendations'], notes = recommendations_table(run_dir, ids, frames['models'], frames)
    frames['bundles'], bundle_notes = bundles_table(run_dir, ids, frames['models'], frames)
    notes += bundle_notes
    frames['metrics'], metric_notes = metrics_table(run_dir, settings['run_id'], frames['models'])
    notes += metric_notes
    frames['run_settings'] = run_settings_table(settings, players_per_tier, exported_at)
    if frames['metrics'].empty:
        notes.append(f'no harness results in {EVALUATION}/: metrics is empty')

    for optional, found in (segment_tables(run_dir, ids), rules_table(run_dir), runtimes_table(run_dir)):
        frames.update(optional)
        notes += found

    tables = {name: to_arrow(name, frames.get(name)) for name in ALL_TABLES if name in TABLES or name in frames}
    problems = [p for found in validate_tables(tables).values() for p in found]
    if problems:
        raise ValueError('The exported tables break the data contract; nothing was written:\n  '
                         + '\n  '.join(problems))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ALL_TABLES:  # an optional table of an earlier export must not stay next to the new ones
        if name not in tables:
            table_path(out_dir, name).unlink(missing_ok=True)
    for name, table in tables.items():
        pq.write_table(table, table_path(out_dir, name))
    problems = [p for found in validate_folder(out_dir).values() for p in found]
    if problems:  # should not happen: the same tables passed in memory
        raise ValueError('The written folder breaks the data contract:\n  ' + '\n  '.join(problems))
    return {
        'run_id': settings['run_id'], 'mode': settings['mode'], 'out_dir': out_dir,
        'rows': {name: table.num_rows for name, table in tables.items()},
        'players_per_tier': frames['player_profile']['user_tier'].value_counts().to_dict(),
        'default_salt': salt == DEFAULT_USER_ID_SALT, 'notes': notes,
    }


# ---------------------------------------------------------------------------
# Command line

EPILOG = f"""\
steps:
  1. Copy the finished run folder (e.g. data/raw/cleaned_data/<run_id>/) to this
     machine. It needs reports/, games/ and features/ (cleaning steps 1-3);
     models/ (chosen_models.json, recommendations/, bundles/) and evaluation/
     are optional and fill the models, recommendations, bundles and metrics
     tables.
  2. From the repository root:
       python -m app.export <run_folder> --out {DEFAULT_OUT.as_posix()}
  3. Start the app on the export:
       PowerShell:  $env:STEAM_APP_DATA_DIR = "{DEFAULT_OUT.as_posix()}"; streamlit run app/Home.py
       bash:        STEAM_APP_DATA_DIR={DEFAULT_OUT.as_posix()} streamlit run app/Home.py

Player IDs are salted hashes of Steam usernames. Every export must use the same
salt (the fixed default, or {USER_ID_SALT_ENV}) so a player keeps one ID.
Check any folder against the contract with: python -m app.contract <folder>
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m app.export', formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EPILOG,
        description='Export the web app\'s Parquet tables from one finished pipeline run folder. '
                    'Needs only pandas and pyarrow (no Spark, no Java).')
    parser.add_argument('run_dir', type=Path, metavar='RUN_FOLDER',
                        help='a finished run folder, e.g. data/raw/cleaned_data/20261206T101500Z_ab12cd34')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT,
                        help=f'output folder for the app tables (default: {DEFAULT_OUT.as_posix()}); a relative '
                             'path starts at the repository root, as STEAM_APP_DATA_DIR does')
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument('--players-per-tier', type=int, default=DEFAULT_PLAYERS_PER_TIER, metavar='N',
                        help=f'demo players exported per tier (default: {DEFAULT_PLAYERS_PER_TIER})')
    sample.add_argument('--all-players', action='store_true',
                        help='export every player (player_library then has millions of rows)')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help=f'seed for picking demo players; the same seed picks the same players '
                             f'(default: {DEFAULT_SEED})')
    parser.add_argument('--overwrite', action='store_true', help='replace an earlier export in --out')
    args = parser.parse_args(argv)
    try:
        summary = export_run(args.run_dir, args.out, None if args.all_players else args.players_per_tier,
                             args.seed, args.overwrite)
    except (ExportError, ValueError) as error:
        print(f'Export failed: {error}', file=sys.stderr)
        return 1
    print(f'Run {summary["run_id"]} ({summary["mode"]} mode) -> {summary["out_dir"]}')
    for name, rows in summary['rows'].items():
        print(f'  {name:16} {rows:10,} rows')
    print('  players per tier: ' + ', '.join(f'{t} {n}' for t, n in sorted(summary['players_per_tier'].items())))
    print('  salt: ' + ('fixed default' if summary['default_salt'] else f'from {USER_ID_SALT_ENV}'))
    for note in summary['notes']:
        print(f'  note: {note}')
    print('All tables pass the data contract. Start the app on them:')
    print(f'  PowerShell:  $env:{DATA_DIR_ENV} = "{summary["out_dir"]}"; streamlit run app/Home.py')
    print(f'  bash:        {DATA_DIR_ENV}="{summary["out_dir"]}" streamlit run app/Home.py')
    return 0


if __name__ == '__main__':
    sys.exit(main())
