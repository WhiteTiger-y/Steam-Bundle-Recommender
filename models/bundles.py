"""Bundle builder: 3-5 game bundles per player, one well-known anchor plus lesser-known picks, inside a budget.

Used by models/07_bundles. All pandas and numpy; no Spark.

A bundle is built from one player's ranked candidates (best first), all priced
(`list_price` > 0), bundleable and not owned:

1. anchor: the best-ranked `can_anchor` game (popular band, priced) whose
   discounted price fits the budget;
2. lesser-known picks: the best games in `GEM_BANDS` (mid, niche) that still
   fit, up to `target_size` games in all. "Best" weighs three things
   (`Compatibility`): the model's rank (engagement), a co-play rule with the
   anchor (moves a game up `RULE_BONUS` places) and a genre the bundle does not
   have yet (moves it up `GENRE_BONUS` places);
3. if the bundle has fewer than `size[0]` games, or costs less than the
   budget's low end, more candidates are added in rank order (lesser-known
   first, then a second popular game) while they fit, up to `size[1]` games.
   A bundle never holds more than `MAX_POPULAR` popular games, so the rest
   is always lesser-known; a player whose list has too few priced
   lesser-known games gets no bundle from that model.

A bundle is kept when it has `size[0]`-`size[1]` games and its `bundle_price`
(list total less the discount) is inside the budget band. If no bundle fits,
the band is widened step by step (`WIDEN_STEPS`: low / f, high x f, up to 2x)
and the bundle is flagged `budget_widened`; the reported band stays the
player's own, so the app shows how far over it is. A player gets up to
`n_bundles` bundles with no game repeated across them, so each bundle has its
own anchor.

The budget band is the 25th-75th percentile of the list prices of the paid
games a player owns, times `target_size`; players with fewer than
`min_priced_games` paid games get the same band computed over every player's
paid games. The discount is the median discount of real game-only bundles of
`size` games in `bundle_data`.
"""
import re

import numpy as np
import pandas as pd

GEM_BANDS = ('mid', 'niche')     # lesser-known popularity bands; app/bundles.py uses the same rule
BUNDLE_SIZE = (3, 5)             # games per bundle (contract: 3-5)
TARGET_SIZE = 4                  # anchor + 3 lesser-known picks when they fit
MAX_POPULAR = 2                  # popular-band games per bundle (the anchor included): 1-2 well-known games
N_BUNDLES = 3                    # bundles per player and model
WIDEN_STEPS = (1.0, 1.25, 1.5, 1.75, 2.0)
MIN_PRICED_GAMES = 3             # paid games a player needs for a personal budget
ANCHOR_TRIES = 10                # anchors tried per bundle (best-ranked first) before widening the budget
BUDGET_QUANTILES = (0.25, 0.75)
RULE_BONUS = 20                  # places a lesser-known game moves up when a co-play rule links it to the anchor
GENRE_BONUS = 20                 # places it moves up when it brings a genre the bundle does not have yet
MONEY = re.compile(r'[^0-9.]')

OUTPUT_COLUMNS = ['user_id', 'model', 'bundle_rank', 'position', 'item_id', 'list_price', 'reason_type',
                  'because_item_id', 'list_total', 'bundle_price', 'discount', 'budget_low', 'budget_high',
                  'budget_source', 'budget_widened', 'anchor_item_id', 'bundle_reason']


# ---------------------------------------------------------------------------
# Discount from real bundles
# ---------------------------------------------------------------------------

def money_value(text):
    """'$66.46' -> 66.46, '25%' -> 25.0; None when there is no number."""
    if text is None:
        return None
    cleaned = MONEY.sub('', str(text))
    try:
        return float(cleaned)
    except ValueError:
        return None


def real_bundle_discounts(records, item_roles, size=BUNDLE_SIZE):
    """Median discount of real game-only bundles with `size` games.

    records: parsed `bundle_data` rows (bundle_price, bundle_final_price, items[item_id]).
    item_roles: mapping app ID -> role from games/item_catalog; a bundle counts only
    when every item is a 'game' (no DLC, soundtracks, videos).
    The discount is worked out from the two prices (the stated one matches them).
    """
    rows = []
    for record in records:
        items = [str(item.get('item_id')) for item in record.get('items') or []]
        full, final = money_value(record.get('bundle_price')), money_value(record.get('bundle_final_price'))
        if not items or not full or final is None or final > full:
            continue
        rows.append({'games': len(items), 'all_games': all(item_roles.get(i) == 'game' for i in items),
                     'discount': 1 - final / full})
    table = pd.DataFrame(rows, columns=['games', 'all_games', 'discount'])
    used = table[table['all_games'] & table['games'].between(*size)]
    if used.empty:
        raise ValueError(f'No game-only bundle with {size[0]}-{size[1]} games in bundle_data')
    return {
        'discount': round(float(used['discount'].median()), 4),
        'bundles_used': int(len(used)),
        'bundles_read': int(len(table)),
        'by_size': {int(n): {'bundles': int(len(g)), 'median': round(float(g['discount'].median()), 4)}
                    for n, g in used.groupby('games')},
    }


# ---------------------------------------------------------------------------
# Budget bands
# ---------------------------------------------------------------------------

def budget_bands(players, owned_prices, target_size=TARGET_SIZE, min_games=MIN_PRICED_GAMES,
                 quantiles=BUDGET_QUANTILES):
    """Budget band per player: budget_low, budget_high (whole dollars), budget_source.

    players: user_ids to cover. owned_prices: user_id, list_price for every owned game.
    Only paid games count. A personal band needs `min_games` of them; the others
    get the band over all players' paid games ('all_players').
    """
    paid = owned_prices[owned_prices['list_price'] > 0]
    low_q, high_q = quantiles
    if paid.empty:
        raise ValueError('No owned game has a price')
    default = (paid['list_price'].quantile(low_q), paid['list_price'].quantile(high_q))
    per_player = paid.groupby('user_id')['list_price']
    counts = per_player.size()
    enough = counts[counts >= min_games].index
    personal = per_player.quantile([low_q, high_q]).unstack().reindex(enough)
    out = pd.DataFrame({'user_id': pd.Series(players, dtype=object).drop_duplicates().to_numpy()})
    out = out.merge(personal.rename(columns={low_q: 'q_low', high_q: 'q_high'}),
                    left_on='user_id', right_index=True, how='left')
    out['budget_source'] = np.where(out['q_low'].notna(), 'own_library', 'all_players')
    out['q_low'] = out['q_low'].fillna(default[0])
    out['q_high'] = out['q_high'].fillna(default[1])
    out['budget_low'] = np.floor(out['q_low'] * target_size).astype('float64')
    out['budget_high'] = np.ceil(out['q_high'] * target_size).astype('float64')
    out['budget_high'] = np.maximum(out['budget_high'], out['budget_low'])
    return out[['user_id', 'budget_low', 'budget_high', 'budget_source']]


# ---------------------------------------------------------------------------
# Compatibility: co-play with the anchor and new genres
# ---------------------------------------------------------------------------

class Compatibility:
    """What the builder knows about how games go together.

    genres: Series item_id -> list of genres; `skip_genres` (how a game is sold,
    not what it is) never count as variety. rules: the FP-Growth rules
    (models/bundle_rules), read in both directions. The bonuses are in places of
    the candidate ranking, so 0 for both gives the plain ranking.
    """

    def __init__(self, genres, rules, skip_genres=(), rule_bonus=RULE_BONUS, genre_bonus=GENRE_BONUS):
        self.rule_bonus, self.genre_bonus = rule_bonus, genre_bonus
        self._index = pd.Index(genres.index)
        sets = [set() if g is None or isinstance(g, float) else set(g) - set(skip_genres) for g in genres]
        bit = {name: 1 << i for i, name in enumerate(sorted(set().union(*sets)))}
        if len(bit) > 62:
            raise ValueError(f'{len(bit)} genres do not fit in one 64-bit mask')
        # One extra slot at the end: a game not in `genres` (code -1) has no genre and no rule.
        self._masks = np.array([sum(bit[g] for g in s) for s in sets] + [0], dtype=np.int64)
        a = self._index.get_indexer(rules['antecedent_item_id'])
        c = self._index.get_indexer(rules['consequent_item_id'])
        known = (a >= 0) & (c >= 0)
        pairs = pd.DataFrame({'a': np.r_[a[known], c[known]], 'c': np.r_[c[known], a[known]]}).drop_duplicates()
        self._partners = {}
        for game, partners in pairs.groupby('a')['c']:
            linked = np.zeros(len(self._masks), dtype=bool)
            linked[partners.to_numpy()] = True
            self._partners[game] = linked

    def codes(self, items):
        return self._index.get_indexer(items)

    def genre_masks(self, codes):
        return self._masks[codes]

    def linked(self, anchor_code, codes):
        """Whether a co-play rule links each game to the anchor."""
        partners = self._partners.get(anchor_code)
        return np.zeros(len(codes), dtype=bool) if partners is None else partners[codes]

    def has_rule(self, items):
        """Whether a co-play rule links any two of these games."""
        codes = self.codes(items)
        return any(self.linked(code, codes).any() for code in codes)


# ---------------------------------------------------------------------------
# One player's bundles
# ---------------------------------------------------------------------------

def bundle_price(list_total, discount):
    return round(list_total * (1 - discount), 2)


def _one_bundle(prices, anchor, gem, free, low, high, discount, size, target_size, max_popular=MAX_POPULAR,
                compat=None, codes=None):
    """Positions (into the candidate arrays) of one bundle inside [low, high], or None.

    Tries anchors in rank order; for each, adds lesser-known games (best first,
    with the bonuses of `compat` when given) up to `target_size`, then other games until the bundle has `size[0]` games and
    reaches `low`. Every addition must keep the discounted price at most `high`.
    """
    keep = 1 - discount
    others = np.flatnonzero(~gem)
    masks = None if compat is None else compat.genre_masks(codes)
    tried = 0
    for a in np.flatnonzero(anchor & free):
        if prices[a] * keep > high:
            continue
        tried += 1
        if tried > ANCHOR_TRIES:
            return None
        picks, total = [a], prices[a]
        place = np.arange(len(prices), dtype=float)
        if compat is not None:
            place -= compat.rule_bonus * compat.linked(codes[a], codes)

        def add_gems(until):
            nonlocal total
            open_ = gem & free
            open_[picks] = False
            while not until():
                open_ &= (total + prices) * keep <= high
                if not open_.any():
                    return
                score = place
                if compat is not None:
                    have = np.bitwise_or.reduce(masks[picks])
                    score = place - compat.genre_bonus * ((masks & ~have) != 0)
                i = int(np.argmin(np.where(open_, score, np.inf)))
                picks.append(i)
                total += prices[i]
                open_[i] = False

        def add(order, until):
            nonlocal total
            for i in order:
                if until():
                    return
                if not gem[i] and sum(not gem[p] for p in picks) >= max_popular:
                    continue
                if free[i] and i not in picks and (total + prices[i]) * keep <= high:
                    picks.append(i)
                    total += prices[i]

        enough = lambda: len(picks) >= size[1] or total * keep >= low
        add_gems(lambda: len(picks) >= target_size)
        add(others, lambda: len(picks) >= size[0])
        add_gems(enough)
        add(others, enough)
        price = total * keep
        if size[0] <= len(picks) <= size[1] and low <= price <= high:
            return picks
    return None


def player_bundles(items, prices, anchor, gem, low, high, discount, n_bundles=N_BUNDLES, size=BUNDLE_SIZE,
                   target_size=TARGET_SIZE, widen_steps=WIDEN_STEPS, compat=None, codes=None):
    """Up to `n_bundles` bundles from one player's candidates (arrays in rank order, best first).

    compat: a Compatibility for the bonuses; codes: `compat.codes(items)` when already known.

    Returns a list of dicts: positions (into the arrays, anchor first), widened (bool).
    No game is used twice.
    """
    prices = np.asarray(prices, dtype=float)
    anchor, gem = np.asarray(anchor, dtype=bool), np.asarray(gem, dtype=bool)
    free = np.ones(len(items), dtype=bool)
    if compat is not None and codes is None:
        codes = compat.codes(items)
    bundles = []
    for _ in range(n_bundles):
        found = None
        for factor in widen_steps:
            picks = _one_bundle(prices, anchor, gem, free, low / factor, high * factor, discount,
                                size, target_size, compat=compat, codes=codes)
            if picks is not None:
                found = {'positions': picks, 'widened': factor > 1.0}
                break
        if found is None:
            break
        free[found['positions']] = False
        bundles.append(found)
    return bundles


def bundle_rows(user_id, model, items, prices, bundles, budget, discount):
    """Output rows (one per bundle game) for one player's bundles; reasons are added later."""
    rows = []
    for rank, bundle in enumerate(bundles, start=1):
        ids = [items[i] for i in bundle['positions']]
        game_prices = [float(prices[i]) for i in bundle['positions']]
        total = round(sum(game_prices), 2)
        for position, (item_id, price) in enumerate(zip(ids, game_prices), start=1):
            rows.append({'user_id': user_id, 'model': model, 'bundle_rank': rank, 'position': position,
                         'item_id': item_id, 'list_price': price, 'list_total': total,
                         'bundle_price': bundle_price(total, discount), 'discount': discount,
                         'budget_low': budget['budget_low'], 'budget_high': budget['budget_high'],
                         'budget_source': budget['budget_source'], 'budget_widened': bundle['widened'],
                         'anchor_item_id': ids[0]})
    return rows


# ---------------------------------------------------------------------------
# Many players
# ---------------------------------------------------------------------------

def _flags(frame):
    return (frame['item_id'].to_numpy(dtype=object), frame['list_price'].to_numpy(dtype=float),
            frame['can_anchor'].to_numpy(dtype=bool), frame['popularity_band'].isin(GEM_BANDS).to_numpy())


def bundles_from_lists(candidates, budgets, model, discount, compat=None, **options):
    """Bundles for every player in `candidates` (user_id, rank, item_id, list_price, can_anchor,
    popularity_band), each player's own ranked list. Unpriced games are skipped."""
    candidates = candidates[candidates['list_price'] > 0].sort_values(['user_id', 'rank'], kind='stable')
    budget_of = budgets.set_index('user_id').to_dict('index')
    items, prices, anchor, gem = _flags(candidates)
    codes = None if compat is None else compat.codes(items)
    rows = []
    for user_id, index in candidates.groupby('user_id', sort=True).indices.items():
        budget = budget_of[user_id]
        found = player_bundles(items[index], prices[index], anchor[index], gem[index],
                               budget['budget_low'], budget['budget_high'], discount, compat=compat,
                               codes=None if codes is None else codes[index], **options)
        rows += bundle_rows(user_id, model, items[index], prices[index], found, budget, discount)
    return rows


def bundles_from_shared_list(ranked, players, owned, budgets, model, discount, compat=None, **options):
    """Bundles for `players` from one ranked list shared by everyone (popularity), skipping each player's
    owned games. ranked: item_id, list_price, can_anchor, popularity_band in rank order (priced only)."""
    ranked = ranked[ranked['list_price'] > 0].reset_index(drop=True)
    items, prices, anchor, gem = _flags(ranked)
    codes = None if compat is None else compat.codes(items)
    owned_by = owned.groupby('user_id')['item_id'].agg(set).to_dict()
    budget_of = budgets.set_index('user_id').to_dict('index')
    rows = []
    for user_id in players:
        mine = owned_by.get(user_id, ())
        keep = ~np.isin(items, list(mine)) if mine else np.ones(len(items), dtype=bool)
        budget = budget_of[user_id]
        found = player_bundles(items[keep], prices[keep], anchor[keep], gem[keep],
                               budget['budget_low'], budget['budget_high'], discount, compat=compat,
                               codes=None if codes is None else codes[keep], **options)
        rows += bundle_rows(user_id, model, items[keep], prices[keep], found, budget, discount)
    return rows


def shared_candidates(popularity, per_band=400):
    """The popularity list the shared builder reads: the `per_band` most-played priced games of each
    band, in overall popularity order (deep enough for anchors and lesser-known picks alike)."""
    priced = popularity[popularity['can_bundle'] & (popularity['list_price'] > 0)]
    priced = priced.sort_values(['train_players', 'train_owners', 'item_id'], ascending=[False, False, True],
                                kind='stable')
    return priced.groupby('popularity_band', sort=False).head(per_band).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def check_bundles(rows, owned, games, reason_types, size=BUNDLE_SIZE, tolerance=0.005):
    """Problems with the bundle rows (an empty list when they are fine).

    owned: user_id, item_id (whole libraries). games: item_id, list_price, can_bundle, can_anchor.
    """
    problems = []
    keys = ['user_id', 'model', 'bundle_rank']
    if rows.duplicated(keys + ['position']).any():
        problems.append('a position appears twice in one bundle')
    if rows.duplicated(['user_id', 'model', 'item_id']).any():
        problems.append('a game appears twice in one player\'s bundles')
    per_bundle = rows.groupby(keys).agg(n=('position', 'size'), top=('position', 'max'), first=('position', 'min'),
                                        total=('list_price', 'sum'), list_total=('list_total', 'first'),
                                        price=('bundle_price', 'first'))
    if ((per_bundle['n'] < size[0]) | (per_bundle['n'] > size[1])).any():
        problems.append(f'a bundle without {size[0]}-{size[1]} games')
    if ((per_bundle['top'] != per_bundle['n']) | (per_bundle['first'] != 1)).any():
        problems.append('positions are not 1..n without gaps')
    if ((per_bundle['total'] - per_bundle['list_total']).abs() > tolerance).any():
        problems.append('list_total is not the sum of the prices')
    if (per_bundle['price'] > per_bundle['list_total'] + tolerance).any():
        problems.append('bundle_price is above list_total')
    ranks = per_bundle.reset_index().groupby(['user_id', 'model'])['bundle_rank'].agg(['max', 'count', 'min'])
    if ((ranks['max'] != ranks['count']) | (ranks['min'] != 1)).any():
        problems.append('bundle_rank is not 1..n without gaps')
    info = games.set_index('item_id')
    known = rows['item_id'].isin(info.index)
    if (~known).any():
        problems.append(f'{int((~known).sum())} games not in the catalog')
    rows = rows[known]
    if (~info['can_bundle'].reindex(rows['item_id']).to_numpy(dtype=bool)).any():
        problems.append('a game that cannot be bundled')
    if (np.abs(info['list_price'].reindex(rows['item_id']).to_numpy() - rows['list_price'].to_numpy())
            > tolerance).any():
        problems.append('a list_price differs from the catalog')
    anchors = rows[rows['position'] == 1]
    if (~info['can_anchor'].reindex(anchors['item_id']).to_numpy(dtype=bool)).any():
        problems.append('a bundle whose first game is not an anchor')
    if (rows['anchor_item_id'] != rows.groupby(keys)['item_id'].transform('first')).any():
        problems.append('anchor_item_id is not the first game')
    if 'reason_type' in rows and (~rows['reason_type'].isin(reason_types)).any():
        problems.append('an unknown reason_type')
    clash = rows[['user_id', 'item_id']].merge(owned[['user_id', 'item_id']].drop_duplicates(), how='inner')
    if len(clash):
        problems.append(f'{len(clash)} bundled games the player already owns')
    return problems


def summary(rows, bands, players_total):
    """Headline numbers per model for the report and the run log. bands: item_id -> popularity_band."""
    rows = rows.assign(is_gem=rows['item_id'].map(bands).isin(GEM_BANDS))
    out = {}
    for model, part in rows.groupby('model'):
        bundles = part.groupby(['user_id', 'bundle_rank']).agg(
            games=('position', 'size'), price=('bundle_price', 'first'), high=('budget_high', 'first'),
            low=('budget_low', 'first'), widened=('budget_widened', 'first'),
            gems=('is_gem', 'sum'))
        fits = (bundles['price'] <= bundles['high'] + 0.005) & (bundles['price'] >= bundles['low'] - 0.005)
        out[model] = {
            'players': int(part['user_id'].nunique()),
            'players_share': round(part['user_id'].nunique() / players_total, 4) if players_total else None,
            'bundles': int(len(bundles)),
            'bundles_per_player': round(len(bundles) / max(part['user_id'].nunique(), 1), 2),
            'games_per_bundle': {int(k): int(v) for k, v in bundles['games'].value_counts().sort_index().items()},
            'fits_own_budget': round(float(fits.mean()), 4),
            'budget_widened': round(float(bundles['widened'].mean()), 4),
            'with_lesser_known': round(float((bundles['gems'] > 0).mean()), 4),
            'lesser_known_share_of_games': round(float(part['is_gem'].mean()), 4),
            'median_bundle_price': round(float(bundles['price'].median()), 2),
        }
    return out
