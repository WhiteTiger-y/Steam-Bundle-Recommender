"""One Steam library -> what the page shows: a taste sprite and three kinds of bundle.

Uses the app's own code (app/live.py), so the page and the app give the same answer.
"""
import numpy as np
import pandas as pd

from app.live import recommend_library
from app.live_bundles import price_tier
from models import als
from models.recommend_steam_id import library_ratings

LEVELS = 4   # steps on each side of zero


def sprite(vector):
    """64 model numbers as 64 digits, '4' = zero, '8' = strongly positive, '0' = strongly negative."""
    vector = np.asarray(vector, dtype=float)
    scale = np.percentile(np.abs(vector), 92) or 1.0
    steps = np.rint(np.clip(vector / scale, -1, 1) * LEVELS).astype(int) + LEVELS
    return ''.join(str(s) for s in steps)


def taste_vector(model, games):
    """The player's 64 numbers: the same ALS fold-in that app/live.player_lists uses."""
    raw = pd.DataFrame(games, columns=['item_id', 'playtime_forever']).astype({'item_id': str})
    library = (raw.merge(model.catalog, on='item_id').groupby('game_group_id', as_index=False)['playtime_forever'].sum()
               .rename(columns={'game_group_id': 'item_id', 'playtime_forever': 'playtime_min'}))
    als_settings = model.settings['als']
    ratings = library_ratings(library, model.signals, als_settings.get('option', 'preference_weight'),
                              model.settings['config'])
    position = {g: i for i, g in enumerate(model.item_ids)}
    known = [(position[g], r) for g, r in zip(ratings['item_id'], ratings['rating']) if g in position]
    if not known:
        return None
    return als.fold_in(model.item_vecs, [p for p, _ in known], [r for _, r in known],
                       als_settings['reg_param'], als_settings['alpha'])


def play(model, user_id, games):
    """Everything the page needs for one library. Holds no account name, link or Steam ID."""
    account = recommend_library(model, user_id, games)
    vector = taste_vector(model, games)
    info = model.games.set_index('item_id')
    position = {g: i for i, g in enumerate(model.item_ids)}
    label = model.settings['models']['blend' if vector is not None else 'popularity']
    rows = account.tables['bundles']
    rows = rows[rows['model'] == label] if len(rows) else rows
    packs = []
    for rank, pack in rows.groupby('bundle_rank'):
        pack = pack.sort_values('position')
        reasons = [r for r in pack['bundle_reason'] if isinstance(r, str) and r]
        packs.append({
            'style': account.styles[label, int(rank)], 'price': round(float(pack['bundle_price'].iat[0]), 2),
            'list': round(float(pack['list_total'].iat[0]), 2), 'tier': price_tier(float(pack['bundle_price'].iat[0])),
            'together': reasons[0] if reasons else None,
            'games': [{
                'id': g.item_id, 'name': info.at[g.item_id, 'name'], 'price': round(float(g.list_price), 2),
                'why': g.reason_text, 'famous': info.at[g.item_id, 'popularity_band'] == 'popular',
                'year': int(info.at[g.item_id, 'release'].year) if pd.notna(info.at[g.item_id, 'release']) else None,
                'sprite': sprite(model.item_vecs[position[g.item_id]]) if g.item_id in position else None,
            } for g in pack.itertuples()]})
    library = account.tables['player_library']
    return {'owned': account.owned, 'played': int((library['playtime_min'] > 0).sum()), 'learned': account.learned,
            'trust': round(float(account.blend_weight), 3), 'sprite': None if vector is None else sprite(vector),
            'bundles': packs}
