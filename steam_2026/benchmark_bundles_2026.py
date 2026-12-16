"""Replay held-out accounts with pilot factors. Export only aggregate results."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from app.live import genre_rows, player_lists
from app.live_bundles import Preferences, STYLES, build_groups, price_tier
from app.live_model import LiveModel
from steam_2026.evaluate_live_2026 import BANDS, DEPTH
from steam_2026.export_live_2026 import DISCOUNT, candidate_tables, genre_baselines

MODELS = {'popularity': 'Popular', 'als_gem': 'ALS + discovery', 'blend': 'Blend'}
SCENARIOS = {'default': Preferences(), 'limited': Preferences(minimum=15, maximum=25)}


def pilot(folder, chosen, split='test'):
    source = folder / 'pilot'
    config, games = candidate_tables(source, chosen)
    training = pd.read_parquet(source / 'ratings.parquet')
    targets = pd.read_parquet(folder / 'targets.parquet')
    if targets.user_id.duplicated().any() or targets.user_id.isin(training.user_id).any():
        raise ValueError('Expected one target per account and no overlap with pilot training.')
    genres = genre_baselines(games, training, config)
    factors = pd.read_parquet(source / 'item_factors.parquet')
    settings = dict(config=config, models=MODELS, discount=DISCOUNT, blend_depth=DEPTH,
                    als=json.loads((source / 'params.json').read_text()), gem_k=BANDS[0],
                    gem_strength=chosen['strength'], blend_k_weight=chosen['weight'])
    # Keep played titles for genre profiles, including games below the recommendation threshold.
    owned = pd.read_parquet(folder / 'interactions.parquet')
    test = targets[targets.split == split].set_index('user_id').item_id
    history = owned[owned.user_id.isin(test.index)]
    games = games[games.can_recommend | games.item_id.isin(history.item_id)]
    model = LiveModel(settings, factors.item_id.to_numpy(), np.stack(factors.features),
                      pd.DataFrame(), pd.DataFrame(), games, genres, pd.read_parquet(source / 'rules.parquet'))
    return model, history.groupby('user_id'), test


def diversity(ids, genres):
    """Mean pairwise genre Jaccard distance in one bundle."""
    pairs = [(genres[i], genres[j]) for i, j in combinations(ids, 2)]
    return sum(1 - len(a & b) / len(a | b) for a, b in pairs) / len(pairs)


def record(counts, seen, rows, labels, name, target, owned, genres, gems, prefs, compat):
    packs = defaultdict(list)
    for row in rows:
        if row['model'] == name:
            packs[row['bundle_rank']].append(row)
    items = [row['item_id'] for pack in packs.values() for row in pack]
    counts['hits'] += int(target in items)
    counts['duplicates'] += len(items) - len(set(items))
    counts['owned'] += sum(i in owned for i in items)
    counts['slots'] += len(items)
    counts['discovery'] += sum(i in gems for i in items)
    seen.update(items)
    styles = Counter()
    cells = set()
    for rank, pack in packs.items():
        ids = [r['item_id'] for r in pack]
        price = pack[0]['bundle_price']
        style = labels[name, rank]
        styles[style] += 1
        cells.add((style, price_tier(price)))
        counts['bundles'] += 1
        counts['diversity'] += diversity(ids, genres)
        counts['co_play'] += int(compat.has_rule(ids))
        counts['genres'] += len(set().union(*(genres[i] for i in ids)))
        counts['within'] += int((prefs.minimum is None or price >= prefs.minimum)
                                and (prefs.maximum is None or price <= prefs.maximum))
        counts['price'] += price
        counts['hits_' + style] += int(target in ids)
    counts['complete'] += int(all(styles[s] == prefs.count for s in STYLES))
    counts['all_tiers'] += int(len(cells) == 9)


def summary(c, seen, n, eligible, pool_size, limited):
    def ratio(key, base):
        return c[key] / base if base else None

    return dict(hits=c['hits'], hit=c['hits'] / n, eligible_hit=ratio('hits', eligible),
                bundles=c['bundles'], items_per_player=c['slots'] / n,
                diversity=ratio('diversity', c['bundles']), co_play=ratio('co_play', c['bundles']),
                genres_per_bundle=ratio('genres', c['bundles']), coverage=len(seen) / pool_size,
                unique_games=len(seen), discovery=ratio('discovery', c['slots']),
                completion=c['complete'] / n, tier_completion=None if limited else c['all_tiers'] / n,
                compliance=ratio('within', c['bundles']) if limited else None,
                duplicate_rate=ratio('duplicates', c['slots']), owned_violations=c['owned'],
                mean_price=ratio('price', c['bundles']),
                style_hits={s: c['hits_' + s] for s in STYLES})


def evaluate(folder):
    results = json.loads((folder / 'results.json').read_text())
    model, history, test = pilot(folder, results['validation'])
    if len(test) != results['test']['accounts']:
        raise ValueError('Mismatched test cohort')
    pool = model.games[model.games.can_bundle & (model.games.list_price > 0)]
    genres = {r.item_id: set(r.genres_clean) for r in pool.itertuples()}
    prices = pool.set_index('item_id').list_price
    gems = set(pool.loc[pool.popularity_band != 'popular', 'item_id'])
    known = set(model.item_ids)
    stats, seen, times = defaultdict(Counter), defaultdict(set), defaultdict(list)
    for index, (uid, target) in enumerate(test.items(), 1):
        library = history.get_group(uid)
        visible = library[library.item_id != target]
        if len(visible) != len(library) - 1:
            raise ValueError('Each target must be hidden exactly once')
        start = perf_counter()
        owned = set(visible.item_id)
        played = visible[visible.playtime_min > 0]
        ratings = played.assign(rating=np.log1p(played.playtime_min / 60))
        _, genre = genre_rows(model, ratings)
        ranks = {}
        player_lists(model, ratings, owned, int(played.item_id.isin(known).sum()), genre, ranks)
        scoring = perf_counter() - start
        for scenario, prefs in SCENARIOS.items():
            start = perf_counter()
            # The estimated band only annotates rows. Explicit limits come from Preferences.
            rows, labels = build_groups(model, uid, ranks, owned, set(),
                                        dict(budget_low=0, budget_high=np.inf, budget_source='all_players'),
                                        genre, prefs)
            times[scenario].append(1000 * (scoring + perf_counter() - start))
            for name in MODELS.values():
                key = (scenario, name)
                record(stats[key], seen[key], rows, labels, name, target, owned, genres, gems, prefs,
                       model.compatibility)
        if index % 100 == 0:
            print(index, 'accounts evaluated', flush=True)

    output = dict(run_id=json.loads((folder / 'snapshot.json').read_text())['run_id'],
                  individual=results['test'], paid_pool=len(pool), scenarios={})
    for scenario, prefs in SCENARIOS.items():
        # Eligibility here is catalog eligibility, independent of the chosen budget.
        eligible = int(test.isin(prices.index).sum())
        models = {name: summary(stats[scenario, name], seen[scenario, name], len(test),
                                eligible, len(pool), prefs.maximum is not None) for name in MODELS.values()}
        output['scenarios'][scenario] = dict(eligible_targets=eligible, models=models,
                                             minimum=prefs.minimum, maximum=prefs.maximum,
                                             p50_ms=float(np.median(times[scenario])),
                                             p95_ms=float(np.percentile(times[scenario], 95)))
    return output


if __name__ == '__main__':
    report = evaluate(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
