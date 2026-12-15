"""The model files the app needs to serve a Steam account that is not in the data set.

The app's tables hold finished lists and bundles for the exported players. For
a new account the app has to work them out itself, so this script copies what
that takes out of a finished run (after models/08_bundle_rules) into one small
folder:

    python -m app.live_model path/to/<run_id> --out data/app_live

It holds game-level data only: the ALS game factors, play-time distributions
per game, prices, the co-play rules and the settings. No player IDs. It stays
under data/, which Git ignores. Needs pandas and pyarrow; no Spark or Java.
"""
import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TABLES = ('item_factors', 'signals', 'catalog', 'games', 'genres', 'rules')
SETTINGS = 'settings.json'
CONFIG_KEYS = ('preference_weights', 'engagement_percentile_cutoff', 'long_playtime_threshold_minutes',
               'non_taste_genres', 'genre_shrinkage', 'genre_score_clip', 'user_tier_edges', 'popularity_band_edges')


@dataclass(frozen=True)
class LiveModel:
    """One loaded folder: the tables above (item_ids and item_vecs are item_factors) and the settings."""
    settings: dict
    item_ids: np.ndarray
    item_vecs: np.ndarray
    signals: pd.DataFrame   # item_id, game_minutes (sorted training playtimes), typical_log
    catalog: pd.DataFrame   # item_id (Steam app), game_group_id
    games: pd.DataFrame     # features/game_popularity + genres_clean, in popularity order
    genres: pd.DataFrame    # genre, population_share, population_like_rate
    rules: pd.DataFrame     # FP-Growth rules (models/bundle_rules.RULE_COLUMNS)

    @cached_property
    def compatibility(self):
        """Co-play and genre bonuses for the bundle builder (models/bundles.Compatibility), built once."""
        from models.bundles import Compatibility
        games = self.games[self.games['can_bundle'].astype(bool)]
        return Compatibility(games.set_index('item_id')['genres_clean'], self.rules,
                             self.settings['config']['non_taste_genres'])


def popularity_order(games: pd.DataFrame) -> pd.DataFrame:
    """Most-played first, as evaluation/harness.popularity_order."""
    return (games.assign(_id=games['item_id'].astype('int64'))
            .sort_values(['train_players', 'train_owners', '_id'], ascending=[False, False, True], kind='stable')
            .drop(columns='_id').reset_index(drop=True))


def build(run_dir, out_dir) -> dict:
    """Write the folder from a finished run; returns the settings."""
    from cleaning.common import load_config
    from models import als, bundles
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    models_dir = run_dir / 'models'
    load = lambda path: json.loads((models_dir / path).read_text(encoding='utf-8'))
    read = lambda path, **kw: pd.read_parquet(run_dir / path, **kw)
    needed = ['als/params.json', 'als_gem/params.json', 'blend/params.json', 'bundles_summary.json', 'bundle_rules']
    missing = [name for name in needed if not (models_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f'{models_dir} lacks {", ".join(missing)}; run models/05, 07 and 08 first')
    params, gem, blend = load('als/params.json'), load('als_gem/params.json'), load('blend/params.json')
    if params.get('option') != 'preference_weight' or gem['alpha'] != params['alpha']:
        raise ValueError('the live lookup supports the preference_weight ALS that the gem boost was built on')

    groups = read('games/game_groups', columns=['game_group_id', 'genres_clean'])
    games = read('features/game_popularity', columns=[
        'item_id', 'name', 'train_owners', 'train_players', 'popularity_band', 'can_recommend', 'can_bundle',
        'can_anchor', 'list_price']).merge(groups.rename(columns={'game_group_id': 'item_id'}), on='item_id', how='left')
    prefs = read('features/preference_signals', columns=['item_id', 'playtime_min'])
    prefs = prefs[prefs['playtime_min'] > 0].sort_values(['item_id', 'playtime_min'])
    signals = prefs.assign(_log=np.log1p(prefs['playtime_min'])).groupby('item_id').agg(
        game_minutes=('playtime_min', list), typical_log=('_log', 'mean')).reset_index()
    genres = read('features/user_genre_scores', columns=['genre', 'population_share', 'population_like_rate'])
    owned = read('features/game_interactions_full', columns=['user_id', 'item_id']).drop_duplicates()
    default = bundles.budget_bands(['-'], owned.merge(games[['item_id', 'list_price']], on='item_id')).iloc[0]

    config = load_config(ROOT)
    name = als.model_name(params)
    settings = {
        'run_id': run_dir.name, 'als': params, 'gem_strength': gem['gem_strength'], 'gem_k': gem['gem_k'],
        'blend_k_weight': blend['k_weight'], 'blend_depth': blend['depth'],
        'discount': load('bundles_summary.json')['discount']['discount'],
        'default_budget': [float(default['budget_low']), float(default['budget_high'])],
        'models': {'popularity': 'global_popularity', 'genre': 'genre_popularity', 'als': name,
                   'als_gem': f"{name}_gem{gem['gem_strength']:g}", 'blend': f"blend_als_pop_K{blend['k_weight']:g}"},
        'config': {key: config[key] for key in CONFIG_KEYS},
    }
    catalog = read('games/item_catalog', columns=['item_id', 'game_group_id']).dropna()
    frames = {'item_factors': read('models/als/item_factors'), 'signals': signals, 'catalog': catalog,
              'games': popularity_order(games), 'genres': genres.drop_duplicates('genre'),
              'rules': read('models/bundle_rules')}
    out_dir.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        frames[table].to_parquet(out_dir / f'{table}.parquet', index=False)
    (out_dir / SETTINGS).write_text(json.dumps(settings, indent=2), encoding='utf-8')
    return settings


def load(folder) -> LiveModel:
    folder = Path(folder)
    settings = json.loads((folder / SETTINGS).read_text(encoding='utf-8'))
    if settings.get('dataset') == '2026':
        if not settings['run_id'].startswith('2026-') or settings['als']['option'] != 'log_hours':
            raise ValueError('Invalid 2026 model settings')
        for table in TABLES:
            actual = hashlib.sha256((folder / f'{table}.parquet').read_bytes()).hexdigest()
            if actual != settings['files'][table]:
                raise ValueError(f'Unexpected 2026 table: {table}')
    t = {table: pd.read_parquet(folder / f'{table}.parquet') for table in TABLES}
    factors = t['item_factors']
    t['signals']['game_minutes'] = t['signals']['game_minutes'].map(np.asarray)
    return LiveModel(settings=settings,
                     item_ids=factors['item_id'].astype(str).to_numpy(dtype=object),
                     item_vecs=np.vstack(factors['features']).astype(np.float32),
                     **{table: t[table] for table in TABLES if table != 'item_factors'})


def main(argv=None):
    from app.settings import DEFAULT_LIVE_DIR
    parser = argparse.ArgumentParser(prog='python -m app.live_model', description=__doc__.splitlines()[0])
    parser.add_argument('run_dir', type=Path, metavar='RUN_FOLDER', help='a finished run, with models/08 done')
    parser.add_argument('--out', type=Path, default=DEFAULT_LIVE_DIR, help=f'output folder (default: {DEFAULT_LIVE_DIR})')
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    settings = build(args.run_dir, out)
    print(f'Live model of run {settings["run_id"]} -> {out}')


if __name__ == '__main__':
    main()
