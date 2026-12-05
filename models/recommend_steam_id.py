"""Live demo: recommendations and a bundle for any public Steam account.

Fetches one player's current library from the Steam Web API, places the player
into the trained ALS model with the fold-in trick (game numbers fixed, only the
player's numbers solved, no retraining), and prints the top picks plus a
"1 popular + 2 lesser-known" bundle. Use it on your own account or on accounts
whose owners agreed.

    $env:STEAM_API_KEY = "<your key>"
    python models/recommend_steam_id.py 76561198XXXXXXXXX
    python models/recommend_steam_id.py my_custom_url_name --gem-strength 4

Needs a finished run with `models/01_als` saved (`<run>/models/als/`). Games
released after the 2016 snapshot are not in the model and are skipped; the
summary says how many. Nothing about the player is written to disk unless
`--save` is given.
"""
import argparse
import json
import os
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from cleaning.common import find_run, load_config, start_spark
from evaluation import harness
from extra_data.fetch_steam_libraries import StopRun, default_opener, fetch_one
from models import als

RESOLVE_URL = 'https://api.steampowered.com/ISteamUser/ResolveVanityURL/v1/'


def resolve_steam_id(value, key, opener=default_opener):
    """A 17-digit Steam ID as is, or a custom profile name resolved through the API."""
    value = value.strip().rstrip('/').split('/')[-1]
    if len(value) == 17 and value.isdigit():
        return value
    status, body = opener(f"{RESOLVE_URL}?{urllib.parse.urlencode({'key': key, 'vanityurl': value})}")
    response = json.loads(body or b'{}').get('response', {}) if status == 200 else {}
    if response.get('success') != 1:
        raise SystemExit(f'Could not find a Steam account called {value!r}.')
    return response['steamid']


def library_ratings(library, signals, option, config):
    """Ratings for the fold-in, on the same scale the saved ALS model was trained with.

    library: pandas (item_id = game group, playtime_min). signals: pandas per game with the
    training players' playtimes (game_minutes: sorted array, typical_log: mean log1p minutes).
    log_hours: log(1 + hours). preference_weight: the cleaning/03 rules without reviews
    (a new player has none): both playtime signals, long playtime with relative engagement,
    or played with little evidence.
    """
    played = library[library['playtime_min'] > 0].copy()
    if played.empty:
        return played.assign(rating=[])
    if option == 'log_hours':
        return played.assign(rating=np.log1p(played['playtime_min'] / 60.0))[['item_id', 'rating']]
    weights, cutoff = config['preference_weights'], config['engagement_percentile_cutoff']
    played = played.merge(signals, on='item_id', how='left')
    played['game_pct'] = [np.searchsorted(m, t, side='left') / len(m) if isinstance(m, np.ndarray) and len(m) else np.nan
                          for m, t in zip(played['game_minutes'], played['playtime_min'])]
    relative = np.log1p(played['playtime_min']) - played['typical_log'].fillna(np.log1p(played['playtime_min']))
    played['user_rel_pct'] = relative.rank(pct=True, method='average') if len(played) > 1 else 0.5
    both = (played['user_rel_pct'] >= cutoff) & (played['game_pct'] >= cutoff)
    long_rel = (played['playtime_min'] > config['long_playtime_threshold_minutes']) & (played['user_rel_pct'] > cutoff)
    played['rating'] = np.where(both, weights['both_playtime_signals'],
                                np.where(long_rel, weights['long_playtime_relative_engagement'],
                                         weights['played_low_evidence']))
    return played[['item_id', 'rating']]


def load_2016(spark, config, games):
    """Saved 2016 ALS, the player's library as game groups, ratings on the model's scale."""
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    model_dir = run_dir / 'models' / 'als'
    if not (model_dir / 'params.json').exists():
        sys.exit('No saved ALS model. Run models/01_als first.')
    fm = als.load_model(spark, model_dir)
    catalog = als.to_pandas(spark.read.parquet(str(run_dir / 'games/item_catalog'))
                            .select('item_id', 'game_group_id').dropna())
    tables = harness.load_run(spark, run_dir)
    popularity = harness.item_popularity(tables['train'], tables['groups'])
    bands = als.to_pandas(tables['game_popularity'].select('item_id', 'name', 'popularity_band', 'can_bundle',
                                                           'can_anchor', 'list_price', 'train_players'))
    allowed = set(als.to_pandas(popularity.select('item_id'))['item_id'])
    owned = pd.DataFrame(games).merge(catalog, on='item_id', how='left')
    unknown = int(owned['game_group_id'].isna().sum())
    library = (owned.dropna(subset=['game_group_id'])
               .groupby('game_group_id', as_index=False)['playtime_forever'].sum()
               .rename(columns={'game_group_id': 'item_id', 'playtime_forever': 'playtime_min'}))
    option = fm.params.get('option', 'preference_weight')
    signals = None
    if option != 'log_hours':
        prefs = spark.read.parquet(str(run_dir / 'features/preference_signals'))
        wanted = spark.createDataFrame(library[['item_id']].astype(str))
        signals = als.to_pandas(prefs.join(wanted, 'item_id').filter('playtime_min > 0')
                                .groupBy('item_id')
                                .agg(F.array_sort(F.collect_list('playtime_min')).alias('game_minutes'),
                                     F.avg(F.log1p('playtime_min')).alias('typical_log')))
        signals['game_minutes'] = signals['game_minutes'].apply(np.asarray)
    ratings = library_ratings(library, signals, option, config)
    return fm, library, unknown, bands, allowed, ratings, run_id, run_dir / 'models' / 'als_gem' / 'params.json'


def load_2026(games):
    """ALS trained on the 2026 libraries (extra_data/als_2026.py): app IDs are the item IDs."""
    out = ROOT / 'data' / 'steam_2026'
    model_dir = out / 'models' / 'als'
    if not (model_dir / 'params.json').exists():
        sys.exit('No 2026 model yet. Run extra_data/als_2026.py after the fetch.')
    fm = als.load_model(None, model_dir)
    table = pd.read_parquet(out / 'games.parquet')
    bands = table.assign(can_bundle=True, can_anchor=table['popularity_band'] == 'popular', list_price=np.nan)
    bands = bands[['item_id', 'name', 'popularity_band', 'can_bundle', 'can_anchor', 'list_price', 'train_players']]
    allowed = set(table.loc[table['can_recommend'], 'item_id'])
    library = pd.DataFrame(games).rename(columns={'playtime_forever': 'playtime_min'})[['item_id', 'playtime_min']]
    unknown = int((~library['item_id'].isin(fm.item_pos.keys())).sum())
    ratings = library_ratings(library, None, 'log_hours', None)
    return fm, library, unknown, bands, allowed, ratings, 'steam_2026', None


def main(argv=None):
    parser = argparse.ArgumentParser(description='Recommendations and a bundle for one public Steam account.')
    parser.add_argument('account', help='17-digit Steam ID or custom profile name')
    parser.add_argument('--top', type=int, default=20, help='games to list (default 20)')
    parser.add_argument('--gem-strength', type=float, default=None,
                        help='gem boost strength (default: the one chosen in models/03_gem_boost, else 0)')
    parser.add_argument('--save', action='store_true', help='write the picks to data/demo/<steam id>.csv')
    parser.add_argument('--data-set', choices=['2016', '2026'], default='2016',
                        help='2016: the project model; 2026: the model from extra_data/als_2026.py (knows recent games)')
    args = parser.parse_args(argv)
    key = os.environ.get('STEAM_API_KEY', '').strip()
    if not key:
        sys.exit('Set STEAM_API_KEY first (PowerShell: $env:STEAM_API_KEY = "<your key>").')

    steam_id = resolve_steam_id(args.account, key)
    try:
        status, games = fetch_one(steam_id, key)
    except StopRun as stop:
        sys.exit(str(stop))
    if status != 'ok':
        sys.exit('This profile hides its game details (private or friends only). Set "Game details" to Public '
                 'in Steam > Profile > Edit Profile > Privacy Settings, then try again.')

    config = load_config(ROOT)
    if args.data_set == '2026':
        fm, library, unknown, bands, allowed, ratings, run_id, gem_params = load_2026(games)
        spark = None
    else:
        spark = start_spark(config, 'SteamDemo')
        fm, library, unknown, bands, allowed, ratings, run_id, gem_params = load_2016(spark, config, games)
    try:
        rows = [(fm.item_pos[g], r) for g, r in zip(ratings['item_id'], ratings['rating']) if g in fm.item_pos]
        if not rows:
            sys.exit(f'None of the played games are in the {args.data_set} model, so there is nothing to learn from.')
        vector = als.fold_in(fm.item_vecs, [p for p, _ in rows], [r for _, r in rows],
                             fm.params['reg_param'], fm.params['alpha'])

        strength = args.gem_strength
        if strength is None:
            strength = json.loads(gem_params.read_text()).get('gem_strength', 0) if gem_params and gem_params.exists() else 0
        cols = np.array([i for i, g in enumerate(fm.item_ids) if g in allowed])
        item_ids, item_vecs = fm.item_ids[cols], fm.item_vecs[cols]
        multiplier = None
        if strength:
            players = bands.set_index('item_id')['train_players'].reindex(item_ids).fillna(0).to_numpy()
            multiplier = als.gem_multiplier(players, strength).astype(np.float32)
        owned_cols = np.array([i for i, g in enumerate(item_ids) if g in set(library['item_id'])], dtype=np.int64)
        top, scores = als.score_top_k(vector[None, :], item_vecs, 200, np.zeros(len(owned_cols), dtype=np.int64),
                                      owned_cols, item_multiplier=multiplier)
        picks = pd.DataFrame({'item_id': item_ids[top[0][top[0] >= 0]], 'score': scores[0][top[0] >= 0]})
        picks = picks.merge(bands, on='item_id', how='left')
        picks.insert(0, 'rank', range(1, len(picks) + 1))

        print(f'\nSteam account: {steam_id} | owned games: {len(games)} | played and in the {args.data_set} model: '
              f'{len(rows)} | not in the model (skipped): {unknown}')
        print(f'Model: {als.model_name(fm.params)} | gem boost strength: {strength:g} | run: {run_id}\n')
        shown = picks.head(args.top)[['rank', 'name', 'popularity_band', 'list_price', 'train_players']]
        print(shown.to_string(index=False))
        anchor = picks[picks['can_anchor'] == True].head(1)
        lesser = picks[(picks['popularity_band'] != 'popular') & (picks['can_bundle'] == True)].head(2)
        print('\nBundle idea (1 popular + 2 lesser-known, from the top 200):')
        for _, g in pd.concat([anchor, lesser]).iterrows():
            price = '' if pd.isna(g['list_price']) else f"  ${g['list_price']:.2f}"
            print(f"  #{g['rank']:<4} {g['name']}  [{g['popularity_band']}]{price}")
        chosen = pd.concat([anchor, lesser])
        if len(chosen) == 3 and chosen['list_price'].notna().all():
            print(f"  Total list price: ${chosen['list_price'].sum():.2f}")
        if args.save:
            out = ROOT / 'data' / 'demo'
            out.mkdir(parents=True, exist_ok=True)
            picks.to_csv(out / f'{steam_id}.csv', index=False)
            print('\nSaved:', out / f'{steam_id}.csv')
    finally:
        if spark is not None:
            spark.stop()


if __name__ == '__main__':
    main()
