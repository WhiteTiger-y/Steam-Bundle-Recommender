"""Shared helpers for the notebooks that relate one data file to another.

Builds one row per game by joining store metadata (``steam_games``) with
per-game summaries of ``steam_reviews`` and ``australian_users_items``, and
provides the correlation measures and heatmaps the notebooks use.

Raw files are read in place. Per-game tables are cached in ``data/cache/``;
they reuse the EDA caches when those exist, otherwise they scan the raw files.
"""
import html
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'raw_files'))
import steam_eda as se  # noqa: E402  (shared loader, cache and chart style)

# The steam_reviews crawl covers 2010-10-15 .. 2018-01-05.
FIRST_REVIEW_DATE = pd.Timestamp('2010-10-15')
REFERENCE_DATE = pd.Timestamp('2018-01-05')

SENTIMENT_ORDER = ['Overwhelmingly Negative', 'Very Negative', 'Negative', 'Mostly Negative', 'Mixed',
                   'Mostly Positive', 'Positive', 'Very Positive', 'Overwhelmingly Positive']
MULTIPLAYER_SPECS = {'Multi-player', 'Online Multi-Player', 'Local Multi-Player', 'Co-op', 'Online Co-op',
                     'Local Co-op', 'Shared/Split Screen', 'Cross-Platform Multiplayer', 'MMO'}
PRICE_GROUPS = ['Free', 'Under $5', '$5-15', '$15-30', '$30+']

# ---------------------------------------------------------------------------
# Per-game tables
# ---------------------------------------------------------------------------

def _price(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and 'free' in value.lower():
        return 0.0
    return np.nan


def store_features():
    """One row per product from steam_games, indexed by app id (string)."""
    rows = []
    for record in se.iter_records('steam_games.json.gz'):
        if not record.get('id'):
            continue
        # Some names arrive HTML-escaped ("Design &amp; Illustration").
        genres = [html.unescape(g) for g in record.get('genres')] if isinstance(record.get('genres'), list) else []
        tags = [html.unescape(t) for t in record.get('tags')] if isinstance(record.get('tags'), list) else []
        specs = record.get('specs') if isinstance(record.get('specs'), list) else []
        sentiment = record.get('sentiment')
        rows.append({
            'id': str(record['id']),
            'name': record.get('app_name') or record.get('title'),
            'price': _price(record.get('price')),
            'release_date': record.get('release_date'),
            'early_access': int(bool(record.get('early_access'))),
            'sentiment': sentiment if sentiment in SENTIMENT_ORDER else None,
            'metascore': pd.to_numeric(record.get('metascore'), errors='coerce'),
            'n_genres': len(genres), 'n_tags': len(tags), 'n_specs': len(specs),
            'is_singleplayer': int('Single-player' in specs),
            'is_multiplayer': int(bool(MULTIPLAYER_SPECS & set(specs))),
            'is_dlc': int('Downloadable Content' in specs),
            'genres': genres, 'tags': tags,
        })
    games = pd.DataFrame(rows).drop_duplicates('id').set_index('id')
    games['is_free'] = (games['price'] == 0).astype('float').where(games['price'].notna())
    release = pd.to_datetime(games['release_date'], format='%Y-%m-%d', errors='coerce')
    release = release.where(release <= REFERENCE_DATE)   # announced / future dates are not usable ages
    games['release_year'] = release.dt.year
    games['game_age'] = (REFERENCE_DATE - release).dt.days / 365.25
    # Years in which a review could have been written: from release (or the start of the crawl) to its end.
    exposure = (REFERENCE_DATE - release.clip(lower=FIRST_REVIEW_DATE)).dt.days / 365.25
    games['review_years'] = exposure.clip(lower=0.25)
    games['sentiment_score'] = games['sentiment'].map({label: i + 1 for i, label in enumerate(SENTIMENT_ORDER)})
    games['price_group'] = pd.cut(games['price'], [-0.01, 0, 5, 15, 30, np.inf], labels=PRICE_GROUPS)
    games['in_bundle'] = games.index.isin(bundle_item_ids()).astype(int)
    return games.drop(columns=['release_date'])


def bundle_item_ids():
    ids = set()
    for record in se.iter_records('bundle_data.json.gz'):
        ids.update(str(item.get('item_id')) for item in record.get('items') or [])
    return ids


def review_stats(refresh=False):
    """Per-game summaries of steam_reviews (all games with at least one review)."""
    def build():
        eda_cache = se.CACHE_DIR / 'steam_reviews_full.pkl'
        if eda_cache.exists():
            print('Using the EDA cache of steam_reviews')
            reviews = pd.read_pickle(eda_cache)[['product_id', 'hours', 'products', 'found_funny',
                                                 'early_access', 'text_length']]
            reviews['product_id'] = reviews['product_id'].astype(str)
        else:
            print('Scanning steam_reviews.json.gz (5-10 minutes the first time)')
            columns = {key: [] for key in ['product_id', 'hours', 'products', 'found_funny', 'early_access', 'text_length']}
            for record in se.iter_records('steam_reviews.json.gz', progress_every=500_000):
                text = record.get('text')
                columns['product_id'].append(str(record.get('product_id')))
                columns['hours'].append(record.get('hours'))
                columns['products'].append(record.get('products'))
                columns['found_funny'].append(record.get('found_funny'))
                columns['early_access'].append(bool(record.get('early_access')))
                columns['text_length'].append(len(text) if isinstance(text, str) else 0)
            reviews = pd.DataFrame(columns)
            for column in ['hours', 'products', 'found_funny']:
                reviews[column] = pd.to_numeric(reviews[column], errors='coerce').astype('float32')
        reviews['under_2h'] = (reviews['hours'] < 2).astype('float32').where(reviews['hours'].notna())
        reviews['funny'] = (reviews['found_funny'].fillna(0) > 0).astype('float32')
        stats = reviews.groupby('product_id', observed=True).agg(
            n_reviews=('hours', 'size'),
            median_hours=('hours', 'median'),
            share_under_2h=('under_2h', 'mean'),
            median_reviewer_library=('products', 'median'),
            median_review_length=('text_length', 'median'),
            share_funny=('funny', 'mean'),
            share_early_access_reviews=('early_access', 'mean'),
        )
        stats.index = stats.index.astype(str)
        return stats
    return se.cached('relations_review_stats', build, refresh=refresh)


def ownership_stats(refresh=False):
    """Per-game ownership and playtime among the Australian users (australian_users_items)."""
    def build():
        eda_cache = se.CACHE_DIR / 'australian_users_items.pkl'
        if eda_cache.exists():
            print('Using the EDA cache of australian_users_items')
            games = pd.read_pickle(eda_cache)['games']
        else:
            print('Scanning australian_users_items.json.gz (about 2 minutes the first time)')
            owners, players, minutes = {}, {}, {}
            for record in se.iter_records('australian_users_items.json.gz', progress_every=20000):
                for item in record.get('items') or []:
                    game = str(item.get('item_id'))
                    forever = item.get('playtime_forever') or 0
                    owners[game] = owners.get(game, 0) + 1
                    if forever > 0:
                        players[game] = players.get(game, 0) + 1
                        minutes.setdefault(game, []).append(forever)
            games = pd.DataFrame({'owners': pd.Series(owners), 'players': pd.Series(players)})
            games['players'] = games['players'].fillna(0)
            games['median_minutes'] = pd.Series({game: float(np.median(v)) for game, v in minutes.items()})
        stats = pd.DataFrame(index=games.index.astype(str))
        stats['owners'] = games['owners'].to_numpy()
        stats['unplayed_rate'] = 1 - games['players'].to_numpy() / games['owners'].to_numpy()
        stats['median_hours_players'] = games['median_minutes'].to_numpy() / 60
        return stats
    return se.cached('relations_ownership_stats', build, refresh=refresh)


def aus_review_stats(refresh=False):
    """Per-game recommend votes from australian_user_reviews (our own players).

    One vote per (user, game). A user who left both a positive and a negative
    vote on the same game is treated as unresolved and not counted, matching
    the cleaning notebook's rule for conflicting votes.
    """
    def build():
        votes = {}
        for record in se.iter_records('australian_user_reviews.json.gz'):
            user = record.get('user_id')
            for review in record.get('reviews') or []:
                item, vote = review.get('item_id'), review.get('recommend')
                if user is None or item is None or not isinstance(vote, bool):
                    continue
                votes.setdefault((user, str(item)), set()).add(vote)
        conflicts = sum(len(v) > 1 for v in votes.values())
        kept = pd.DataFrame([(item, next(iter(v))) for (_, item), v in votes.items() if len(v) == 1],
                            columns=['item_id', 'recommend'])
        print(f'{len(votes):,} (user, game) votes, {conflicts} with conflicting votes left out')
        stats = kept.groupby('item_id')['recommend'].agg(n_aus_reviews='size', n_aus_recommend='sum')
        stats['n_aus_recommend'] = stats['n_aus_recommend'].astype(int)
        return stats
    return se.cached('relations_aus_review_stats', build, refresh=refresh)

# ---------------------------------------------------------------------------
# Hidden gems: eligibility, shrinkage and scores
# ---------------------------------------------------------------------------

# Genres that mark software rather than games: the eight used for
# `recommendation_eligible` in the old cleaning pipeline, plus Photo Editing. The pipeline now uses cleaning/game_rules.py.
SOFTWARE_GENRES = {'Utilities', 'Design & Illustration', 'Animation & Modeling', 'Audio Production',
                   'Video Production', 'Software Training', 'Web Publishing', 'Education', 'Photo Editing'}
# Whole words that mark test builds, servers, demos, extras and hardware rather than games.
# "Test Drive" is a racing series, so "test" followed by "drive" is allowed.
NON_GAME_NAME = re.compile(r'\b(?:test(?!\s+drive)|testing|server|demo|beta|soundtrack|ost|sdk|playtest|'
                           r'benchmark|dedicated|steam controller|steam link)\b', re.IGNORECASE)


def eligible_games(store=None):
    """Store products with a ``removed_by`` column: the first rule that removes it, or None if kept.

    Rules, applied in order: no name, DLC, software genre, non-game name.
    """
    store = store_features() if store is None else store
    names = store['name'].fillna('').astype(str).str.strip()
    rules = {
        'no name': names.eq(''),
        'DLC': store['is_dlc'].eq(1),
        'software genre': store['genres'].map(lambda genres: bool(SOFTWARE_GENRES & set(genres))),
        'non-game name': names.str.contains(NON_GAME_NAME),
    }
    removed_by = pd.Series(None, index=store.index, dtype='object')
    for reason, mask in rules.items():
        removed_by = removed_by.mask(removed_by.isna() & mask, reason)
    result = store.copy()
    result['removed_by'] = removed_by
    for reason, mask in rules.items():
        result[f'rule: {reason}'] = mask
    return result


def shrink_rate(successes, n, k, prior):
    """Bayesian average of a rate: (successes + k * prior) / (n + k).

    With few observations the result stays near ``prior``; with many it
    approaches the game's own rate. ``k`` is how many observations the prior is worth.
    """
    return (successes + k * prior) / (n + k)


def shrink_value(value, n, k, prior):
    """The same pull toward ``prior`` for a value such as median hours: (n * value + k * prior) / (n + k)."""
    return (n * value + k * prior) / (n + k)


# Shrunk quality signals and whether a higher value is better.
QUALITY_SIGNALS = {
    'sentiment_score': True,
    'recommend_rate': True,
    'played_rate': True,
    'median_hours': True,
    'share_under_2h': False,
}
OPINION_SIGNALS = ['sentiment_score', 'recommend_rate', 'share_under_2h']


def shrunk_signals(games, k):
    """Shrunk quality signals for a table holding the raw per-game counts.

    Needs: sentiment_score, n_aus_reviews, n_aus_recommend, owners, players,
    median_hours_players, n_reviews, share_under_2h_raw, genres.
    A signal is missing (NaN) when the game has no observations for it.
    """
    out = pd.DataFrame(index=games.index)
    out['sentiment_score'] = games['sentiment_score']   # Steam's own label: already based on many reviews

    voted = games['n_aus_reviews'] > 0
    prior = games.loc[voted, 'n_aus_recommend'].sum() / games.loc[voted, 'n_aus_reviews'].sum()
    out['recommend_rate'] = shrink_rate(games['n_aus_recommend'], games['n_aus_reviews'], k, prior).where(voted)

    owned = games['owners'] > 0
    prior = games.loc[owned, 'players'].sum() / games.loc[owned, 'owners'].sum()
    out['played_rate'] = shrink_rate(games['players'], games['owners'], k, prior).where(owned)

    reviewed = games['n_reviews'] > 0
    under = games['share_under_2h_raw'] * games['n_reviews']
    prior = under[reviewed].sum() / games.loc[reviewed, 'n_reviews'].sum()
    out['share_under_2h'] = shrink_rate(under, games['n_reviews'], k, prior).where(reviewed)

    # Median hours among players, pulled toward the typical value for the game's genres.
    played = games['players'] > 0
    hours = games.loc[played, ['genres', 'median_hours_players']].explode('genres')
    genre_median = hours.groupby('genres')['median_hours_players'].median()
    overall = games.loc[played, 'median_hours_players'].median()
    prior = games['genres'].map(
        lambda genres: float(np.mean([genre_median[g] for g in genres if g in genre_median]))
        if any(g in genre_median for g in genres) else overall)
    out['median_hours'] = shrink_value(games['median_hours_players'], games['players'], k, prior).where(played)
    return out


def score_gems(games, k=20, quality_cutoff=0.70, popularity_cutoff=0.50, min_signals=2, min_evidence=30,
               need_opinion=True, signals=None):
    """Quality score, popularity percentile, gem score and gem flag for every game in ``games``.

    - quality_score: mean percentile rank of the shrunk quality signals the game
      has (each signal ranked over the games that have it; ``share_under_2h`` is
      reversed because lower is better). NaN with fewer than ``min_signals``.
    - popularity_pct: percentile rank of log_owners (log10 of 1 + known owners) among all games in ``games``.
    - is_gem: quality_score >= quality_cutoff, popularity_pct <= popularity_cutoff,
      evidence (owners + Australian votes + worldwide reviews) >= min_evidence and,
      with ``need_opinion``, at least one signal that is not Australian playtime.
    - gem_score: quality_score * (1 - popularity_pct).

    ``signals`` limits the score to some of the QUALITY_SIGNALS (default: all).
    """
    used = list(QUALITY_SIGNALS) if signals is None else list(signals)
    shrunk = shrunk_signals(games, k)
    ranks = pd.DataFrame({name: (shrunk[name] if QUALITY_SIGNALS[name] else -shrunk[name]).rank(pct=True)
                          for name in used})
    out = shrunk.copy()
    out['n_signals'] = ranks.notna().sum(axis=1)
    out['n_opinion_signals'] = ranks[[s for s in OPINION_SIGNALS if s in used]].notna().sum(axis=1)
    out['evidence'] = games['owners'] + games['n_aus_reviews'] + games['n_reviews']
    out['quality_score'] = ranks.mean(axis=1).where(out['n_signals'] >= min_signals)
    out['popularity_pct'] = games['log_owners'].rank(pct=True)
    out['gem_score'] = out['quality_score'] * (1 - out['popularity_pct'])
    enough = (out['evidence'] >= min_evidence) & ((out['n_opinion_signals'] > 0) if need_opinion else True)
    out['is_gem'] = ((out['quality_score'] >= quality_cutoff) & (out['popularity_pct'] <= popularity_cutoff)
                     & enough).fillna(False).astype(bool)
    return out


def gem_base_table(refresh=False):
    """Eligible games joined with every raw count the gem score needs (one row per game).

    Adds: owners, players, unplayed_rate, median_hours_players (australian_users_items),
    known_owners (owners, or Australian reviewers if more) and log_owners = log10(1 + known_owners),
    n_reviews, share_under_2h_raw (steam_reviews), n_aus_reviews, n_aus_recommend
    (australian_user_reviews), release (date) and log columns. Missing counts become 0.
    """
    games = eligible_games()
    games = games[games['removed_by'].isna()].drop(columns=[c for c in games.columns if c.startswith('rule: ')])
    games = games.drop(columns=['removed_by'])
    games = (games.join(ownership_stats(refresh=refresh), how='left')
             .join(review_stats(refresh=refresh)[['n_reviews', 'share_under_2h']]
                   .rename(columns={'share_under_2h': 'share_under_2h_raw'}), how='left')
             .join(aus_review_stats(refresh=refresh), how='left'))
    for column in ['owners', 'n_reviews', 'n_aus_reviews', 'n_aus_recommend']:
        games[column] = games[column].fillna(0).astype(int)
    games['players'] = (games['owners'] * (1 - games['unplayed_rate'].fillna(0))).round().astype(int)
    # A few games (e.g. Team Fortress 2, Source mods) are missing from australian_users_items although
    # our users reviewed them. Anyone who reviewed a game had it, so popularity counts them as owners.
    games['known_owners'] = games[['owners', 'n_aus_reviews']].max(axis=1)
    games['log_owners'] = np.log10(1 + games['known_owners'])
    games['log_n_reviews'] = np.log10(1 + games['n_reviews'])
    games['release'] = REFERENCE_DATE - pd.to_timedelta(games['game_age'] * 365.25, unit='D')
    games['release'] = games['release'].dt.normalize()
    return games


def dummies(lists, top=None, min_count=1):
    """0/1 columns from a Series of lists (genres or tags)."""
    counts = lists.explode().dropna().value_counts()
    counts = counts[counts >= min_count]
    keep = counts.index if top is None else counts.index[:top]
    return pd.DataFrame({value: lists.map(lambda items, v=value: int(v in items)) for value in keep}, index=lists.index)

# ---------------------------------------------------------------------------
# Correlation measures (numpy only)
# ---------------------------------------------------------------------------

def _pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    denominator = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / denominator) if denominator > 0 else np.nan


def _residual(values, control):
    """What is left of ``values`` after a straight-line fit on ``control``."""
    design = np.column_stack([np.ones_like(control), control])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def correlation_matrix(df, rows, cols, control=None, min_n=30):
    """Spearman correlation of every ``rows`` column with every ``cols`` column.

    Each pair uses the games where both values are present. With ``control``,
    returns the partial Spearman correlation: both variables are ranked, the
    ranked control's straight-line effect is removed from each, and the
    leftovers are correlated. Pairs with fewer than ``min_n`` games are blank.
    A 0/1 column ranked this way gives the point-biserial correlation on ranks.

    Returns (r, n): two DataFrames with ``rows`` as index and ``cols`` as columns.
    """
    r = pd.DataFrame(np.nan, index=rows, columns=cols)
    n = pd.DataFrame(0, index=rows, columns=cols)
    for row in rows:
        for col in cols:
            if row == col or (control is not None and control in (row, col)):
                continue
            needed = [row, col] + ([control] if control is not None else [])
            pair = df[needed].dropna()
            n.loc[row, col] = len(pair)
            if len(pair) < min_n:
                continue
            ranked = pair.rank().to_numpy(dtype='float64')
            x, y = ranked[:, 0], ranked[:, 1]
            if control is not None:
                x, y = _residual(x, ranked[:, 2]), _residual(y, ranked[:, 2])
            r.loc[row, col] = _pearson(x, y)
    return r, n


def phi_matrix(binary):
    """Phi coefficient (Pearson correlation of two 0/1 columns) for every pair of columns."""
    values = binary.to_numpy(dtype='float64')
    values = values - values.mean(axis=0)
    covariance = values.T @ values
    scale = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
    with np.errstate(invalid='ignore', divide='ignore'):
        phi = covariance / scale
    return pd.DataFrame(phi, index=binary.columns, columns=binary.columns)


def cramers_v(table):
    """Cramér's V (0 = no association, 1 = perfect) for a contingency table of counts."""
    observed = np.asarray(table, dtype='float64')
    observed = observed[observed.sum(axis=1) > 0][:, observed.sum(axis=0) > 0]
    total = observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / total
    chi2 = ((observed - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (total * (min(observed.shape) - 1)))), float(chi2)

# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------

# Diverging: red (negative) - neutral grey - blue (positive).
DIVERGING = LinearSegmentedColormap.from_list(
    'red_grey_blue', ['#b3302f', '#e34948', '#f0aaa8', '#f0efec', '#9ec5f4', '#2a78d6', '#184f95'])
SEQUENTIAL = LinearSegmentedColormap.from_list('blue', se.BLUE_RAMP)
WEAK = 0.1   # |r| below this is treated as no relationship


def heatmap(matrix, title, n=None, ax=None, limit=None, fmt='{:.2f}', xlabel=None, ylabel=None,
            mask_upper=False, width=None):
    """Correlation heatmap on a diverging scale centred on zero.

    Each cell shows its value. Values weaker than |0.1| are printed in grey.
    If ``n`` is given, cells resting on noticeably fewer games than the rest
    (under 90% of the largest count) show their number of games in brackets.
    """
    values = matrix.to_numpy(dtype='float64')
    if mask_upper:
        values = np.where(np.triu(np.ones_like(values, dtype=bool)), np.nan, values)
    if limit is None:
        largest = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 0.3
        limit = max(0.3, np.ceil(largest * 10) / 10)
    rows, cols = values.shape
    if ax is None:
        cell = 0.62 if cols <= 12 else 0.42
        _, ax = plt.subplots(figsize=(width or max(6, 2.6 + cell * cols), max(3, 1.4 + cell * rows)))
    image = ax.imshow(values, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect='auto')
    counts = None if n is None else n.to_numpy(dtype='float64')
    size = 8 if cols <= 12 else 6.5
    for i in range(rows):
        for j in range(cols):
            value = values[i, j]
            if not np.isfinite(value):
                continue
            strong = abs(value) > 0.6 * limit
            color = '#ffffff' if strong else (se.INK if abs(value) >= WEAK else se.MUTED)
            text = fmt.format(value)
            if counts is not None and counts[i, j] < 0.9 * counts.max():
                text += f'\n({se.compact(counts[i, j])})'
            ax.text(j, i, text, ha='center', va='center', fontsize=size, color=color, linespacing=1.1)
    ax.set_xticks(range(cols), [se.short(c, 26) for c in matrix.columns], rotation=40, ha='right')
    ax.set_yticks(range(rows), [se.short(r, 30) for r in matrix.index])
    ax.tick_params(length=0)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    colorbar = ax.figure.colorbar(image, ax=ax, shrink=0.8, pad=0.02)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=8, length=0)
    return ax


def table_heatmap(table, title, fmt=se.compact, ax=None, xlabel=None, ylabel=None, colorbar_label=None):
    """Heatmap of counts or shares on a single-hue (light to dark blue) scale."""
    values = table.to_numpy(dtype='float64')
    rows, cols = values.shape
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 3 + 1.0 * cols), max(3, 1.2 + 0.5 * rows)))
    image = ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=np.nanmax(values), aspect='auto')
    for i in range(rows):
        for j in range(cols):
            value = values[i, j]
            dark = value > 0.55 * np.nanmax(values)
            ax.text(j, i, fmt(value), ha='center', va='center', fontsize=9, color='#ffffff' if dark else se.INK)
    long_labels = max(len(str(c)) for c in table.columns) > 10
    ax.set_xticks(range(cols), [str(c) for c in table.columns], rotation=35 if long_labels else 0,
                  ha='right' if long_labels else 'center')
    ax.set_yticks(range(rows), [str(r) for r in table.index])
    ax.tick_params(length=0)
    ax.grid(visible=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    colorbar = ax.figure.colorbar(image, ax=ax, shrink=0.8, pad=0.02, format=FuncFormatter(lambda v, _p: fmt(v)))
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=8, length=0)
    if colorbar_label:
        colorbar.set_label(colorbar_label)
    return ax


def reference_line(ax, value, label):
    """Dashed vertical reference line on a bar chart, labelled above the plot so it never covers bars."""
    ax.axvline(value, color=se.INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(label, xy=(value, 1), xycoords=('data', 'axes fraction'), xytext=(0, 3),
                textcoords='offset points', ha='center', va='bottom', color=se.INK_2, fontsize=9)


def strongest(matrix, k=10, threshold=WEAK):
    """The ``k`` strongest relationships in a matrix, as a tidy table."""
    long = matrix.stack().rename('r').reset_index()
    long.columns = ['row', 'column', 'r']
    long = long[long['r'].abs() >= threshold]
    return long.reindex(long['r'].abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)
