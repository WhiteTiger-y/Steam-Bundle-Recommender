"""Backlog profile logic without Streamlit: a player's library joined to games, the backlog summary
and the genre scores. The Backlog profile page calls these; tests/test_app_backlog.py tests them.
"""
import pandas as pd

from app.contract import GENRE_SCORE_RANGE

LIBRARY_COLUMNS = ['item_id', 'name', 'genres', 'list_price', 'play_status', 'playtime_min', 'preference_label']


def display_name(name, item_id) -> str:
    """The game's name, or a placeholder with its ID when the name is unknown."""
    return f'Unknown game ({item_id})' if pd.isna(name) else str(name)


def price_label(price) -> str:
    """'Free', '$9.99', or '–' when the price is unknown."""
    if pd.isna(price):
        return '–'
    return 'Free' if price == 0 else f'${price:,.2f}'


def _as_list(values) -> list:
    return [] if values is None or isinstance(values, float) else [str(v) for v in values]


def player_library(library: pd.DataFrame, games: pd.DataFrame, user_id: str) -> pd.DataFrame:
    """The player's owned games joined to games, sorted by display name; LIBRARY_COLUMNS.

    ``name`` is the display name (never null); ``genres`` is genres_clean as a
    list; ``list_price`` is null when unknown.
    """
    rows = library[library['user_id'] == user_id]
    info = games[['item_id', 'name', 'genres_clean', 'list_price', 'can_price']]
    joined = rows.merge(info, on='item_id', how='left', validate='many_to_one')
    joined['name'] = [display_name(n, i) for n, i in zip(joined['name'], joined['item_id'])]
    joined['genres'] = joined['genres_clean'].map(_as_list)  # arrays from Parquet; NaN for a game not in games
    joined['list_price'] = joined['list_price'].where(joined['can_price'].eq(True))  # NaN (game not in games) -> False
    return (joined[LIBRARY_COLUMNS]
            .sort_values(['name', 'item_id'], key=lambda s: s.astype(str).str.lower(), kind='stable')
            .reset_index(drop=True))


def backlog_summary(games: pd.DataFrame) -> dict:
    """Counts and backlog value for a frame from ``player_library``.

    ``backlog_share`` is unplayed / owned (None when nothing is owned), as in
    player_profile. ``backlog_value`` sums the known list prices of unplayed
    games; ``unpriced_unplayed`` counts those without a known price.
    """
    status = games['play_status']
    owned, unplayed = len(games), int((status == 'unplayed').sum())
    prices = games.loc[status == 'unplayed', 'list_price']
    return {
        'owned_games': owned,
        'played_games': int((status == 'played').sum()),
        'unplayed_games': unplayed,
        'unknown_games': int((status == 'unknown').sum()),
        'backlog_share': unplayed / owned if owned else None,
        'backlog_value': float(prices.sum()),
        'unpriced_unplayed': int(prices.isna().sum()),
    }


def unplayed_table(games: pd.DataFrame) -> pd.DataFrame:
    """The unplayed games for display: Game, Genres (comma-separated), Price."""
    rows = games[games['play_status'] == 'unplayed']
    return pd.DataFrame({
        'Game': rows['name'].to_list(),
        'Genres': [', '.join(g) if len(g) else '–' for g in rows['genres']],
        'Price': [price_label(p) for p in rows['list_price']],
    })


def genre_scores(player_genres: pd.DataFrame, user_id: str) -> pd.DataFrame:
    """The player's genre rows, most-played first (then by exposure, then name).

    Columns: genre, played_games, exposure_score, satisfaction_score (null
    when unknown). Scores are clipped to GENRE_SCORE_RANGE again in case a
    table slips past validation.
    """
    rows = player_genres[player_genres['user_id'] == user_id]
    low, high = GENRE_SCORE_RANGE
    out = rows[['genre', 'played_games', 'exposure_score', 'satisfaction_score']].copy()
    out['exposure_score'] = out['exposure_score'].clip(low, high)
    out['satisfaction_score'] = out['satisfaction_score'].clip(low, high)
    return (out.sort_values(['played_games', 'exposure_score', 'genre'], ascending=[False, False, True],
                            kind='stable')
            .reset_index(drop=True))


def genre_scores_long(scores: pd.DataFrame) -> pd.DataFrame:
    """``genre_scores`` in long form for charting: genre, played_games, score_type, score (null kept).

    score_type is 'Exposure' or 'Satisfaction'; ``order`` keeps the genre order.
    """
    scores = scores.reset_index(drop=True).assign(order=lambda d: range(len(d)))
    long = scores.melt(id_vars=['genre', 'played_games', 'order'],
                       value_vars=['exposure_score', 'satisfaction_score'],
                       var_name='score_type', value_name='score')
    long['score_type'] = long['score_type'].map({'exposure_score': 'Exposure', 'satisfaction_score': 'Satisfaction'})
    return long.sort_values(['score_type', 'order'], kind='stable').reset_index(drop=True)
