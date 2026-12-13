"""Helpers for the proposal's remaining objectives: player segments, diversity, exposure,
and confidence intervals for hit rates.

Pure numpy/pandas so they are easy to test. Used by models/09_player_segments,
models/10_beyond_accuracy and models/11_confidence_intervals.
"""
from itertools import combinations

import numpy as np
import pandas as pd


# ---------- diversity and exposure ----------

def genre_set(genres):
    """A frozenset of genre names from a list/array (empty when missing)."""
    if genres is None or (isinstance(genres, float) and np.isnan(genres)):
        return frozenset()
    return frozenset(str(g) for g in genres)


def jaccard_distance(a, b):
    """1 - |a & b| / |a | b|; 0 for two empty sets (nothing to tell them apart)."""
    union = a | b
    return 0.0 if not union else 1.0 - len(a & b) / len(union)


def intra_list_diversity(genre_sets):
    """Average pairwise genre distance inside one list (0 = all same genres, 1 = no overlap).

    None for lists with fewer than two games.
    """
    sets = list(genre_sets)
    if len(sets) < 2:
        return None
    pairs = [jaccard_distance(a, b) for a, b in combinations(sets, 2)]
    return float(np.mean(pairs))


def list_diversity(lists, genres_of, group_cols):
    """Diversity per list: ILD and number of distinct genres.

    lists: rows with group_cols + item_id. genres_of: Series item_id -> genre list.
    Returns one row per list with ild and distinct_genres.
    """
    sets = lists['item_id'].map(genres_of).map(genre_set)
    frame = lists[group_cols].assign(_g=sets.to_numpy())
    rows = []
    for key, part in frame.groupby(group_cols, sort=False)['_g']:
        gs = part.tolist()
        rows.append((*(key if isinstance(key, tuple) else (key,)), intra_list_diversity(gs),
                     len(frozenset().union(*gs)) if gs else 0))
    return pd.DataFrame(rows, columns=[*group_cols, 'ild', 'distinct_genres'])


def gini(counts):
    """Gini coefficient of exposure counts (0 = every game shown equally, near 1 = a few games get all)."""
    x = np.sort(np.asarray(counts, dtype=float))
    if x.size == 0 or x.sum() == 0:
        return 0.0
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def bundle_stats(bundles, genres_of, band_of_item):
    """Per bundle model: size, genre mix, co-play reasons, lesser-known share, price.

    bundles: one row per bundle game (user_id, model, bundle_rank, item_id, bundle_price,
    and bundle_reason when FP-Growth has run). genres_of, band_of_item: Series by item_id.
    """
    keys = ['user_id', 'model', 'bundle_rank']
    div = list_diversity(bundles, genres_of, keys)
    reason = (bundles['bundle_reason'].fillna('').astype(str).str.len() > 0 if 'bundle_reason' in bundles
              else pd.Series(False, index=bundles.index))
    per_bundle = (bundles.assign(_reason=reason.to_numpy()).groupby(keys)
                  .agg(games=('item_id', 'size'), price=('bundle_price', 'first'), reason=('_reason', 'any'))
                  .reset_index().merge(div, on=keys))
    bands = bundles['item_id'].map(band_of_item)
    lesser = bundles.assign(_lesser=bands.isin(['mid', 'niche']).to_numpy()).groupby('model')['_lesser'].mean()
    table = per_bundle.groupby('model').agg(
        players=('user_id', 'nunique'), bundles=('games', 'size'), games_per_bundle=('games', 'mean'),
        genres_per_bundle=('distinct_genres', 'mean'), bundle_ild=('ild', 'mean'),
        with_coplay_reason=('reason', 'mean'), median_price=('price', 'median'))
    table['lesser_known_games'] = lesser
    table['distinct_games'] = bundles.groupby('model')['item_id'].nunique()
    return table


def revenue_scenario(bundles, band_of_item, take_rates):
    """What would be spent if a share of players bought their top-ranked bundle (a scenario).

    Each game's share of a bundle price is its list price times (bundle price / list total).
    Returns one row per model and take rate with total spend and the share going to
    lesser-known (mid and niche) games.
    """
    top = bundles[bundles['bundle_rank'] == bundles.groupby(['user_id', 'model'])['bundle_rank'].transform('min')]
    top = top.assign(_paid=top['list_price'] * top['bundle_price'] / top['list_total'],
                     _lesser=top['item_id'].map(band_of_item).isin(['mid', 'niche']).to_numpy())
    rows = []
    for model, part in top.groupby('model'):
        spend = part.groupby('user_id')['bundle_price'].first().sum()
        lesser = part.loc[part['_lesser'], '_paid'].sum() / part['_paid'].sum() if part['_paid'].sum() else 0.0
        for rate in take_rates:
            rows.append({'model': model, 'take_rate': rate, 'buyers': rate * part['user_id'].nunique(),
                         'spend': rate * spend, 'to_lesser_known': rate * spend * lesser,
                         'lesser_known_share': lesser})
    return pd.DataFrame(rows)


def band_of(players, edges):
    """Popularity band from training players: niche < edges[0] <= mid < edges[1] <= popular."""
    players = np.asarray(players, dtype=float)
    return np.where(players >= edges[1], 'popular', np.where(players >= edges[0], 'mid', 'niche'))


# ---------- clustering helpers ----------

def adjusted_rand_index(a, b):
    """Agreement between two labelings (1 = identical groups, about 0 = random)."""
    a = pd.factorize(pd.Series(a))[0]
    b = pd.factorize(pd.Series(b))[0]
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=np.int64)
    np.add.at(table, (a, b), 1)
    comb2 = lambda x: x * (x - 1) / 2.0
    sum_cells = comb2(table).sum()
    sum_a, sum_b = comb2(table.sum(1)).sum(), comb2(table.sum(0)).sum()
    total = comb2(len(a))
    expected = sum_a * sum_b / total if total else 0.0
    top = 0.5 * (sum_a + sum_b) - expected
    return 1.0 if top == 0 else float((sum_cells - expected) / top)


def name_segments(profile, overall, genre_cols, min_lift=1.25):
    """Readable names from cluster averages compared with all clustered players.

    profile: one row per segment with library_games, hours, backlog_share, top_game_share
    and genre share columns. overall: the same columns for everyone (a Series).
    """
    names = {}
    for seg, row in profile.iterrows():
        size = ('Big library' if row['library_games'] >= 1.5 * overall['library_games']
                else 'Small library' if row['library_games'] <= 0.6 * overall['library_games'] else 'Mid library')
        parts = [size]
        if row['backlog_share'] >= overall['backlog_share'] + 0.10:
            parts.append('big backlog')
        elif row['backlog_share'] <= overall['backlog_share'] - 0.10:
            parts.append('plays most of it')
        if row['top_game_share'] >= overall['top_game_share'] + 0.15:
            parts.append('one-game focus')
        lifts = {g: row[g] / overall[g] for g in genre_cols if overall[g] > 0}
        best = max(lifts, key=lifts.get) if lifts else None
        if best is not None and lifts[best] >= min_lift:
            parts.append(f"{best.replace('genre_', '').replace('_', ' ')} fans")
        names[seg] = ', '.join(parts)
    # keep names unique
    seen = {}
    for seg in sorted(names):
        base = names[seg]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            names[seg] = f'{base} ({seen[base]})'
    return names


# ---------- confidence intervals ----------

Z95 = 1.959963984540054   # two-sided 95%


def wilson_interval(rate, n, z=Z95):
    """Wilson score interval (low, high) for a hit rate measured on n answers."""
    if n <= 0:
        raise ValueError('n must be positive')
    if not 0 <= rate <= 1:
        raise ValueError('rate must be between zero and one')
    denom = 1 + z * z / n
    center = (rate + z * z / (2 * n)) / denom
    half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denom
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def unpaired_difference(rate_a, n_a, rate_b, n_b, z=Z95):
    """Difference a - b with an unpaired interval: (difference, low, high).

    Conservative when both models are scored on the same players and tend to hit for the
    same ones: a paired interval would be narrower, but it needs hits per player.
    """
    diff = rate_a - rate_b
    half = z * np.sqrt(rate_a * (1 - rate_a) / n_a + rate_b * (1 - rate_b) / n_b)
    return float(diff), float(diff - half), float(diff + half)
