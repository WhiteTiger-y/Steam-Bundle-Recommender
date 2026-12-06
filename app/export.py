"""Export the web app's tables from one finished pipeline run.

Reads a run folder (normally a copy of the frozen run) with pandas and pyarrow
and writes the eight tables of the data contract (``app/contract.py``,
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
- writes ``metrics`` from the harness results in ``evaluation/`` (empty when
  the run has not been evaluated) and empty ``recommendations`` and
  ``bundles`` until the models produce them;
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

from app.contract import (GENRE_SCORE_RANGE, TABLES, anonymize_user_id, arrow_schema,  # noqa: E402
                          table_path, validate_folder, validate_tables)
from app.settings import (DATA_DIR_ENV, DEFAULT_USER_ID_SALT, MOCK_DATA_DIR, USER_ID_SALT_ENV,  # noqa: E402
                          user_id_salt)

DEFAULT_OUT = Path('data/app_export')
DEFAULT_PLAYERS_PER_TIER = 200
DEFAULT_SEED = 42
REPORT = 'reports/03_user_cleaning.json'  # written when cleaning step 3 finishes; holds the run's settings
EVALUATION = 'evaluation'                 # harness results, <model>__<split>.json (optional)

# The Parquet folders read from the run, and the columns used from each.
SOURCES = {
    'games/game_groups': ['game_group_id', 'name', 'genres_clean', 'tags', 'list_price', 'can_price', 'is_free',
                          'can_recommend', 'can_bundle'],
    'features/game_popularity': ['item_id', 'train_players', 'popularity_band', 'can_anchor'],
    'features/user_tiers': ['user_id', 'library_owned_games', 'library_played_games', 'library_user_tier',
                            'eval_group'],
    'features/game_interactions_full': ['user_id', 'item_id', 'playtime_min', 'play_status'],
    'features/preference_signals': ['user_id', 'item_id', 'preference_label'],
    'features/user_genre_scores': ['user_id', 'genre', 'played_games', 'exposure_score', 'satisfaction_score'],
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
    """SOURCES[name] columns of one Spark output folder, optionally only rows of `users` (raw IDs).

    pyarrow skips Spark's _SUCCESS and .crc files.
    """
    dataset = ds.dataset(run_dir / name, format='parquet')
    columns = SOURCES[name]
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


def metrics_table(run_dir: Path, run_id: str) -> tuple[pd.DataFrame, list]:
    """One row per (model, split, answer set, group, K) from evaluation/*.json; notes on what was skipped."""
    rows, notes = [], []
    for path in sorted((run_dir / EVALUATION).glob('*.json')):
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
    tables = {table_path(out, name).name for name in TABLES}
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
    frames = player_tables(run_dir, players, anonymizer(players['user_id'], salt))
    frames['games'] = games_table(run_dir)
    frames['metrics'], notes = metrics_table(run_dir, settings['run_id'])
    frames['run_settings'] = run_settings_table(settings, players_per_tier, exported_at)
    if frames['metrics'].empty:
        notes.append(f'no harness results in {EVALUATION}/: metrics is empty')
    notes.append('recommendations and bundles are empty until the models produce them')

    tables = {name: to_arrow(name, frames.get(name)) for name in TABLES}
    problems = [p for found in validate_tables(tables).values() for p in found]
    if problems:
        raise ValueError('The exported tables break the data contract; nothing was written:\n  '
                         + '\n  '.join(problems))
    out_dir.mkdir(parents=True, exist_ok=True)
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
     evaluation/ is optional and fills the metrics table.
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
