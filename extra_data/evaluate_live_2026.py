"""Evaluate new-player fold-in with independent validation and test accounts."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from app.live_model import popularity_order
from models import als

DEPTH = 200
BANDS = [10, 100]


def blend(items, popular, n, k):
    weight = n / (n + k)
    scores = {}
    for ids, w in [(items, weight), (popular, 1 - weight)]:
        for i, item in enumerate(ids):
            scores[item] = scores.get(item, 0.) + w * (1 - i / DEPTH)
    return sorted(scores, key=lambda item: (-scores[item], item))[:20]


def metrics(lists, targets, recent, available):
    hits = np.array([row[:20].index(t) + 1 if t in row[:20] else 0 for row, t in zip(lists, targets)])
    return dict(hit=float((hits > 0).mean()), ndcg=float(np.where(hits, 1 / np.log2(1 + hits.clip(1)), 0).mean()),
                coverage=len({i for row in lists for i in row[:20]}) / available,
                recent_hit=float((hits[recent] > 0).mean()) if recent.any() else None)


def evaluate(folder):
    pilot = folder / 'pilot'
    factors = pd.read_parquet(pilot / 'item_factors.parquet')
    params = json.loads((pilot / 'params.json').read_text())
    fm = als.FactorModel([], [], factors.item_id, np.stack(factors.features), params)
    games = popularity_order(pd.read_parquet(pilot / 'games.parquet'))
    owned = pd.read_parquet(folder / 'interactions.parquet')
    targets = pd.read_parquet(folder / 'targets.parquet').set_index('user_id')
    history = owned[owned.user_id.isin(targets.index) & owned.item_id.ne(owned.user_id.map(targets.item_id))]
    libraries = history.groupby('user_id').item_id.agg(set)
    played = history[(history.playtime_min > 0) & history.item_id.isin(fm.item_pos)]
    count = played.groupby('user_id').size()
    vectors = {}
    for user, rows in played.groupby('user_id'):
        vectors[user] = als.fold_in(fm.item_vecs, rows.item_id.map(fm.item_pos),
                                    np.log1p(rows.playtime_min / 60), params['reg_param'], params['alpha'])
    results = {}
    for split in ['validation', 'test']:
        answers = targets[targets.split == split]
        recent = answers.item_id.isin(games[games.release.dt.year > 2016].item_id).to_numpy()
        users = answers.index
        vecs = np.stack([vectors.get(u, np.zeros(params['rank'], dtype=np.float32)) for u in users])
        grid = {}
        for minimum in ([5, 10, 20] if split == 'validation' else [chosen['minimum']]):
            pool = games[games.train_players >= minimum]
            ids = pool.item_id.to_numpy()
            pos = dict(zip(ids, range(len(ids))))
            exclude = [(i, pos[g]) for i, u in enumerate(users) for g in libraries[u] if g in pos]
            rr, cc = np.asarray(exclude, dtype=int).reshape(-1, 2).T
            items = fm.item_vecs[pool.item_id.map(fm.item_pos).to_numpy()]
            pop = []
            for u in users:
                head = ids[:DEPTH + len(libraries[u])]
                pop.append([i for i in head if i not in libraries[u]][:DEPTH])
            def measure(rows):
                return metrics(rows, answers.item_id, recent, len(ids))
            for strength in ([0, 1, 2, 4] if split == 'validation' else [0, chosen['strength']]):
                mult = als.gem_multiplier(pool.train_players, strength, BANDS[0])
                idx, _ = als.score_top_k(vecs, items, DEPTH, rr, cc, item_multiplier=mult)
                ranked = [ids[ix[ix >= 0]].tolist() if u in vectors else pop[i] for i, (u, ix) in enumerate(zip(users, idx))]
                if not strength:
                    plain = measure(ranked)
                    continue
                boosted = measure(ranked)
                for k in ([2, 5, 10, 20] if split == 'validation' else [chosen['weight']]):
                    mixed = [blend(a, b, count.get(u, 0), k) for a, b, u in zip(ranked, pop, users)]
                    grid[f'{minimum}-{strength}-{k}'] = dict(
                        minimum=minimum, strength=strength, weight=k, candidates=len(ids),
                        popularity=measure(pop), als=plain, boosted=boosted, blend=measure(mixed))
        if split == 'validation':
            chosen = max(grid.values(), key=lambda r: (r['blend']['ndcg'], r['boosted']['coverage']))
            (folder / 'validation_grid.json').write_text(json.dumps(grid, indent=2))
        results[split] = dict(next(iter(grid.values())) if split == 'test' else chosen,
                              accounts=len(users), recent=int(recent.sum()), learned=sum(u in vectors for u in users))
        print(split, results[split], flush=True)
    (folder / 'results.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]))
