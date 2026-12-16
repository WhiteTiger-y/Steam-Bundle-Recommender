"""Package the 2026 serving model for the Steam link panel."""
import json
from pathlib import Path
import sys
import tempfile

import pandas as pd

from app.contract import popularity_bands
from app.live_model import CONFIG_KEYS, TABLES, popularity_order
from cleaning.common import load_config
from steam_2026.catalog_2026 import ROOT, digest
from steam_2026.evaluate_live_2026 import BANDS, DEPTH
from models.bundles import budget_bands


def genre_baselines(games, ratings, config):
    total = ratings.groupby('item_id').rating.sum()
    rows = []
    for game in games[games.train_players > 0].itertuples():
        genres = set(game.genres_clean) - set(config['non_taste_genres'])
        for genre in sorted(genres):
            rows.append((genre, game.train_players / len(genres), total[game.item_id] / len(genres)))
    frame = pd.DataFrame(rows, columns=['genre', 'count', 'rating']).groupby('genre').sum()
    return pd.DataFrame({'population_share': frame['count'] / frame['count'].sum(),
                         'population_like_rate': frame.rating / frame['count']}).reset_index()


DISCOUNT = 0.2503


def candidate_tables(source, chosen):
    """Apply identical eligibility rules to either fit using only its own player counts."""
    config = {key: value for key, value in load_config(ROOT).items() if key in CONFIG_KEYS}
    config.update(popularity_band_edges=BANDS)
    config['non_taste_genres'] = [*config['non_taste_genres'], 'Free To Play']
    games = popularity_order(pd.read_parquet(source / 'games.parquet'))
    games['popularity_band'] = popularity_bands(games.train_players, *BANDS)
    games['can_recommend'] = games.train_players >= chosen['minimum']
    games['can_price'] = games.list_price.notna()
    games['is_free'] = games.list_price.eq(0).astype('boolean').where(games.can_price)
    games['can_bundle'] = games.can_recommend & games.can_price
    games['can_anchor'] = games.can_bundle & (games.list_price > 0) & games.popularity_band.eq('popular')
    return config, games


def export(folder, out):
    if out.exists():
        raise FileExistsError(f'Choose a fresh destination: {out}')
    source = folder / 'serving'
    snapshot = json.loads((folder / 'snapshot.json').read_text())
    chosen = json.loads((folder / 'results.json').read_text())['validation']
    config, games = candidate_tables(source, chosen)
    owned = pd.read_parquet(folder / 'interactions.parquet')
    default = budget_bands(['-'], owned.merge(games[['item_id', 'list_price']], on='item_id')).iloc[0]
    ratings = pd.read_parquet(source / 'ratings.parquet')
    settings = dict(snapshot, dataset='2026', als=json.loads((source / 'params.json').read_text()),
                    config=config, minimum=chosen['minimum'], gem_strength=chosen['strength'], gem_k=BANDS[0],
                    blend_depth=DEPTH, blend_k_weight=chosen['weight'], discount=DISCOUNT,
                    discount_source='Simulated using the historical 2016 pipeline discount',
                    default_budget=[float(default.budget_low), float(default.budget_high)],
                    models=dict(popularity='global_popularity', genre='genre_popularity',
                                als='als_2026', als_gem='als_2026_discovery', blend='blend_2026'))
    frames = {'games': games, 'genres': genre_baselines(games, ratings, config),
              'catalog': pd.read_parquet(folder / 'catalog.parquet'),
              'signals': pd.DataFrame(columns=['item_id', 'game_minutes', 'typical_log']),
              'rules': pd.read_parquet(source / 'rules.parquet'),
              'item_factors': pd.read_parquet(source / 'item_factors.parquet')}
    if len(frames['item_factors']) != (games.train_players > 0).sum():
        raise ValueError('Missing trained factors')
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        files = {}
        for name in TABLES:
            path = Path(temp) / f'{name}.parquet'
            frames[name].to_parquet(path, index=False)
            files[name] = digest(path)
        settings['files'] = files
        (Path(temp) / 'settings.json').write_text(json.dumps(settings, indent=2))
        Path(temp).rename(out)
    print('Candidates', games.can_recommend.sum(), 'post-2016', (games.can_recommend & (games.release.dt.year > 2016)).sum(),
          'anchors', games.can_anchor.sum(), 'rules', len(frames['rules']), 'budget', settings['default_budget'])


if __name__ == '__main__':
    export(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'data/app_live_2026')
