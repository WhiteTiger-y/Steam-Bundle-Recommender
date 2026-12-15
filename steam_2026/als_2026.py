"""Train ALS on the 2026 libraries (the second, separate data set) so recent games are known.

Reads `data/steam_2026/libraries.jsonl` (written by `fetch_steam_libraries.py`),
keeps public libraries, and:

1. builds a games table: app ID, name (from the API), training players, popularity
   band (same `popularity_band_edges` as the 2016 set);
2. tests ALS the same hide-one-game way as the 2016 harness, in a small form: for
   every player with at least 5 played games, one random played game is hidden;
   ALS and global popularity each recommend the top K unowned games; hit@K and
   NDCG@K are reported for both;
3. retrains on all ratings and saves the model for the live demo
   (`python models/recommend_steam_id.py <account> --data-set 2026`).

Ratings are log(1 + hours) for played games (the 2026 set has no reviews, so the
2016 preference weights cannot be rebuilt). Nothing here touches the 2016 run.

    python steam_2026/als_2026.py                # defaults: rank 64, alpha 10, K 20
    python steam_2026/als_2026.py --alpha 20 --min-players 10
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from cleaning.common import load_config, start_spark
from steam_2026.fetch_steam_libraries import latest_records
from models import als


def load_libraries(out_dir):
    """One row per (player, game) from the public 2026 libraries, plus game names."""
    rows, names = [], {}
    for record in latest_records(out_dir / 'libraries.jsonl').values():
        if record['status'] != 'ok':
            continue
        for game in record['games']:
            rows.append((record['steam_id'], game['item_id'], int(game['playtime_forever'])))
            if game.get('item_name'):
                names[game['item_id']] = game['item_name']
    owned = pd.DataFrame(rows, columns=['user_id', 'item_id', 'playtime_min']).drop_duplicates(['user_id', 'item_id'])
    return owned, names


def games_table(owned, names, min_players, band_edges):
    played = owned[owned['playtime_min'] > 0]
    players = played.groupby('item_id')['user_id'].nunique().rename('train_players')
    games = owned[['item_id']].drop_duplicates().set_index('item_id').join(players).fillna({'train_players': 0})
    games['train_players'] = games['train_players'].astype('int64')
    low, high = band_edges
    games['popularity_band'] = np.where(games['train_players'] >= high, 'popular',
                                        np.where(games['train_players'] >= low, 'mid', 'niche'))
    games['name'] = [names.get(i, '') for i in games.index]
    games['can_recommend'] = (games['train_players'] >= min_players) & (games['name'] != '')
    return games.reset_index()


def hide_one(played, min_played, seed=7):
    """One random played game per player with at least `min_played` played games."""
    counts = played.groupby('user_id')['item_id'].transform('size')
    eligible = played[counts >= min_played].sort_values(['user_id', 'item_id'])
    return eligible.sample(frac=1.0, random_state=seed).groupby('user_id', sort=False).head(1)


def hit_ndcg(recs, hidden, k):
    """recs: pandas user_id, item_id, rank. Players without a list count as misses."""
    merged = hidden[['user_id', 'item_id']].merge(recs[['user_id', 'item_id', 'rank']], how='left')
    hit = merged['rank'].notna() & (merged['rank'] <= k)
    gain = np.where(hit, 1.0 / np.log2(merged['rank'].fillna(k + 1) + 1), 0.0)
    return float(hit.mean()), float(gain.mean())


def popularity_recs(games, owned_train, users, k):
    order = games[games['can_recommend']].sort_values(['train_players', 'item_id'], ascending=[False, True])
    head = order['item_id'].tolist()[:k + 2000]
    owned_by = owned_train.groupby('user_id')['item_id'].apply(set).to_dict()
    rows = []
    for u in users:
        mine = owned_by.get(u, set())
        picks = [g for g in head if g not in mine][:k]
        rows += [(u, g, r) for r, g in enumerate(picks, start=1)]
    return pd.DataFrame(rows, columns=['user_id', 'item_id', 'rank'])


def als_recs(fm, games, owned_train, users, k, spark, work_dir):
    work_dir = Path(work_dir)
    users_df = als.from_pandas(spark, pd.DataFrame({'user_id': list(users)}), 'user_id string', work_dir / 'users')
    cand = als.from_pandas(spark, games[games['can_recommend']][['item_id']], 'item_id string', work_dir / 'candidates')
    owned = als.from_pandas(spark, owned_train[['user_id', 'item_id']], 'user_id string, item_id string',
                            work_dir / 'owned')
    return als.to_pandas(als.recommend(fm, users_df, cand, owned, k, work_dir=work_dir / 'recs'))


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train and test ALS on the 2026 libraries.')
    parser.add_argument('--out', default='data/steam_2026')
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--alpha', type=float, default=10.0)
    parser.add_argument('--reg-param', type=float, default=0.05)
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--min-players', type=int, default=5, help='players a game needs to be recommended')
    parser.add_argument('--min-played', type=int, default=5, help='played games a player needs to be tested')
    args = parser.parse_args(argv)
    out_dir = (ROOT / args.out).resolve()
    config = load_config(ROOT)

    owned, names = load_libraries(out_dir)
    if owned.empty:
        sys.exit('No public libraries yet. Run steam_2026/fetch_steam_libraries.py fetch first.')
    games = games_table(owned, names, args.min_players, config['popularity_band_edges'])
    played = owned[owned['playtime_min'] > 0]
    print(f"Players: {owned['user_id'].nunique():,} | games: {len(games):,} "
          f"(recommendable: {int(games['can_recommend'].sum()):,}) | played pairs: {len(played):,}")

    spark = start_spark(config, 'SteamALS2026')
    try:
        hidden = hide_one(played, args.min_played)
        hidden_keys = set(zip(hidden['user_id'], hidden['item_id']))
        keep = [key not in hidden_keys for key in zip(owned['user_id'], owned['item_id'])]
        owned_train = owned[keep]
        train_games = games_table(owned_train, names, args.min_players, config['popularity_band_edges'])
        ratings = owned_train[owned_train['playtime_min'] > 0].assign(
            rating=lambda d: np.log1p(d['playtime_min'] / 60.0).astype('float32'))[['user_id', 'item_id', 'rating']]
        ratings_sp = als.from_pandas(spark, ratings, 'user_id string, item_id string, rating float',
                                     out_dir / '_work' / 'ratings_test')
        started = time.time()
        fm = als.fit_als(ratings_sp, rank=args.rank, reg_param=args.reg_param, alpha=args.alpha)
        users = hidden['user_id'].tolist()
        results = {'test_players': len(users), 'k': args.k}
        for label, recs in [('popularity', popularity_recs(train_games, owned_train, users, args.k)),
                            ('als', als_recs(fm, train_games, owned_train, users, args.k, spark,
                                             out_dir / '_work' / 'recs_test'))]:
            hit, ndcg = hit_ndcg(recs, hidden, args.k)
            results[label] = {f'hit@{args.k}': round(hit, 4), f'ndcg@{args.k}': round(ndcg, 4)}
            print(f'{label:>10}: hit@{args.k} {hit:.4f} | ndcg@{args.k} {ndcg:.4f}')
        print(f'Test run took {time.time() - started:.0f}s')

        all_ratings = played.assign(rating=lambda d: np.log1p(d['playtime_min'] / 60.0).astype('float32'))
        all_sp = als.from_pandas(spark, all_ratings[['user_id', 'item_id', 'rating']],
                                 'user_id string, item_id string, rating float', out_dir / '_work' / 'ratings_all')
        final = als.fit_als(all_sp, rank=args.rank, reg_param=args.reg_param, alpha=args.alpha)
        final.params.update({'option': 'log_hours', 'negative': 0.0, 'data_set': '2026'})
        model_dir = out_dir / 'models' / 'als'
        empty = spark.createDataFrame([], 'user_id string, item_id string, rank int, score double')
        als.save_model(spark, final, empty, model_dir)
        games.to_parquet(out_dir / 'games.parquet', index=False)
        results.update({'params': final.params, 'players': int(owned['user_id'].nunique()), 'games': len(games)})
        (out_dir / 'als_2026_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        print('Saved model:', model_dir)
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
