"""Fit the 2026 pilot and serving factors separately, keeping the 2016 run read-only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cleaning.common import load_config, start_spark
from steam_2026.catalog_2026 import ROOT
from models import als, bundle_rules


def split(owned):
    played = owned[owned.playtime_min > 0]
    counts = played.groupby('user_id').size()
    users = np.random.default_rng(42).permutation(counts[counts >= 5].index)
    n = len(users) // 10
    targets = played[played.user_id.isin(users[:2*n])].groupby('user_id').sample(n=1, random_state=42)
    targets = targets.assign(split=np.where(targets.user_id.isin(users[:n]), 'validation', 'test'))
    return owned[~owned.user_id.isin(targets.user_id)], targets


def game_stats(games, owned):
    players = owned[owned.playtime_min > 0].groupby('item_id').size()
    out = games.copy()
    out['train_players'] = out.item_id.map(players).fillna(0).astype(int)
    out['train_owners'] = out.item_id.map(owned.groupby('item_id').size()).fillna(0).astype(int)
    return out


def co_play_rules(spark, dest):
    """FP-Growth rules of one fit, from its own ratings only (the pilot's never see held-out accounts)."""
    stats = pd.read_parquet(dest / 'games.parquet')
    played = pd.read_parquet(dest / 'ratings.parquet')
    priced = stats[(stats.list_price > 0) & (stats.train_players >= 5)]
    baskets = (played[played.item_id.isin(priced.item_id)].sort_values(
        ['playtime_min', 'item_id'], ascending=[False, True]).groupby('user_id').head(30)
        .groupby('user_id').item_id.agg(list))
    baskets = baskets[baskets.str.len() >= 2]
    baskets.rename('items').to_frame().to_parquet(dest / 'baskets.parquet', index=False)
    rules = bundle_rules.mine_rules(spark.read.parquet(str(dest / 'baskets.parquet')), min_support=0.005)
    rules.toPandas().to_parquet(dest / 'rules.parquet', index=False)
    print(dest.name, 'rules complete', flush=True)


def train(folder):
    config = load_config(ROOT)
    owned = pd.read_parquet(folder / 'interactions.parquet')
    games = pd.read_parquet(folder / 'games.parquet')
    train_rows, targets = split(owned)
    targets.to_parquet(folder / 'targets.parquet', index=False)
    spark = start_spark(config, 'SteamLive2026')
    try:
        for name, rows in [('pilot', train_rows), ('serving', owned)]:
            dest = folder / name
            dest.mkdir(exist_ok=True)
            stats = game_stats(games, rows)
            stats.to_parquet(dest / 'games.parquet', index=False)
            played = rows[rows.playtime_min > 0].copy()
            played['rating'] = np.log1p(played.playtime_min / 60).astype('float32')
            played.to_parquet(dest / 'ratings.parquet', index=False)
            ratings = spark.read.parquet(str(dest / 'ratings.parquet'))
            fm = als.fit_als(ratings.select('user_id', 'item_id', 'rating'), alpha=10)
            fm.params.update(option='log_hours', negative=0.0)
            pd.DataFrame({'item_id': fm.item_ids, 'features': list(fm.item_vecs)}).to_parquet(
                dest / 'item_factors.parquet', index=False)
            (dest / 'params.json').write_text(json.dumps(fm.params))
            print(name, fm.params, flush=True)
            co_play_rules(spark, dest)
    finally:
        spark.stop()


if __name__ == '__main__':
    train(Path(sys.argv[1]).resolve())
