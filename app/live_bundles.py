"""Session-only preferences and bundle strategies for the 2026 live demo."""
import re
from dataclasses import dataclass

import numpy as np

from models import bundles

STYLES = ('Best Match', 'Explore', 'Budget')


def words(text):
    return ' '.join(re.findall(r'\w+', re.sub('[™®©]', '', text).casefold()))


@dataclass(frozen=True)
class Preferences:
    series: str = ''
    tags: tuple = ()
    interests: tuple = ()
    minimum: float | None = None
    maximum: float | None = None
    count: int = 3

    def excluded(self, games):
        prefixes = tuple(words(s) + ' ' for s in self.series.split(',') if words(s))
        blocked = set(self.tags)
        if not prefixes and not blocked:
            return set()
        return {g.item_id for g in games[games.can_recommend | games.can_bundle].itertuples()
                if (prefixes and (words(g.name or '') + ' ').startswith(prefixes))
                or (blocked and (blocked.intersection(g.tags) or blocked.intersection(g.genres_clean)))}


# Inclusive USD bounds on the rounded, discounted bundle price.
TIERS = (('Cheap', 0, 14.99, 10), ('Medium', 15, 34.99, 22), ('High', 35, np.inf, 45))


def price_tier(price):
    return next(name for name, low, high, _ in TIERS if low <= price <= high)


def _pick(prices, anchors, gems, free, discount, low, high, target, style):
    """Try a window around the target first, then the full permitted interval.

    Build a ranked prefix and search for a final game that fits the remaining
    price range. Only the explicit bounds and tier edges are hard constraints.
    """
    keep = 1 - discount
    sizes = {'Best Match': (3, 4, 5), 'Explore': (4, 3, 5), 'Budget': (5, 4, 3)}[style]
    available = free & (prices * keep <= high + .005)
    starts = np.flatnonzero(anchors & available)
    discovery = np.flatnonzero(gems & available)
    if not len(starts) or not len(discovery):
        return None
    target = min(high, max(low, target))
    windows = [(max(low, target * .8), min(high, target * 1.2)), (low, high)]
    for floor, ceiling in dict.fromkeys(windows):
        for size in sizes:
            if available.sum() < size or prices[available].max() * size * keep < floor - .005:
                continue
            for anchor in starts[:40]:
                # Leave room for the remaining games, particularly on low budgets.
                picks = [anchor]
                total = prices[anchor]
                for i in discovery[:100]:
                    if len(picks) == size - 1:
                        break
                    if (total + prices[i]) * keep < ceiling:
                        picks.append(i)
                        total += prices[i]
                if len(picks) != size - 1:
                    continue
                totals = (total + prices) * keep
                fits = available & (totals >= floor - .005001) & (totals <= ceiling + .005001)
                fits[picks] = False
                for last in np.flatnonzero(fits):
                    price = bundles.bundle_price(round(total + prices[last], 2), discount)
                    if floor <= price <= ceiling:
                        return picks + [last], price
    return None


def build_groups(model, user_id, rankings, owned, excluded, budget, main_genre, preferences):
    """Build each model independently. Map contiguous ranks to styles even when a group is short."""
    settings = model.settings
    games = model.games
    pool = games[games.can_bundle & games.can_recommend & (games.list_price > 0)
                 & ~games.item_id.isin(owned | excluded)].set_index('item_id')
    sources = {'popularity': (pool, pool)}
    if 'als' in rankings:
        def ranked(key):
            ids = rankings[key]
            return pool.loc[ids[ids.isin(pool.index)]]
        sources['als_gem'] = (ranked('als'), ranked('als_gem'))
        blended = ranked('blend')
        sources['blend'] = (blended, blended)

    rows, styles = [], {}
    for key, (standard, boosted) in sources.items():
        label = settings['models'][key]
        used = set()
        rank = 0
        for style in STYLES:
            ranked_pool = boosted if style == 'Explore' else standard
            frame = ranked_pool.loc[~ranked_pool.index.isin(used)]
            if frame.empty:
                continue
            # Trade some rank for variety or price, without promoting the tail indiscriminately.
            priority = np.arange(len(frame), dtype=float)
            if style == 'Explore' and main_genre:
                priority += 100 * frame.genres_clean.map(lambda genres: main_genre in genres).to_numpy()
            if style == 'Budget':
                priority += 10 * frame.list_price.to_numpy()
            if preferences.interests:
                liked = set(preferences.interests)
                hits = [bool(liked.intersection(g) or liked.intersection(t))
                        for g, t in zip(frame.genres_clean, frame.tags)]
                priority -= 250 * np.asarray(hits)
            frame = frame.iloc[priority.argsort(kind='stable')]
            ids, prices = frame.index.to_numpy(), frame.list_price.to_numpy(dtype=float)
            anchors = frame.can_anchor.to_numpy(dtype=bool)
            gems = frame.popularity_band.isin(bundles.GEM_BANDS).to_numpy()
            free = np.ones(len(frame), dtype=bool)
            discount = settings['discount']
            minimum = preferences.minimum if preferences.minimum is not None else 0
            maximum = preferences.maximum if preferences.maximum is not None else np.inf
            # Cycle through valid tiers. A single-tier budget can still get three choices.
            ranges = [(max(minimum, lo), min(maximum, hi), target)
                      for _, lo, hi, target in TIERS if lo <= maximum and hi >= minimum]
            packs = []
            while ranges and len(packs) < preferences.count:
                lo, hi, target = ranges.pop(0)
                found = _pick(prices, anchors, gems, free, discount, lo, hi, target, style)
                if found is None:
                    continue
                picks, price = found
                free[picks] = False
                used.update(ids[picks])
                outside = not budget['budget_low'] <= price <= budget['budget_high']
                packs.append(dict(positions=picks, widened=outside))
                ranges.append((lo, hi, target))
            for row in bundles.bundle_rows(user_id, label, ids, prices, packs, budget, discount):
                row['bundle_rank'] += rank
                styles[label, row['bundle_rank']] = style
                rows.append(row)
            rank += len(packs)
    return rows, styles
