"""Library and backlog logic without Streamlit: a player's library joined to games, the backlog summary
and the genre scores. The Library page calls these; tests/test_app_backlog.py tests them.
"""
import pandas as pd

from app.contract import GENRE_SCORE_RANGE

LIBRARY_COLUMNS = ['item_id', 'name', 'genres', 'list_price', 'play_status', 'playtime_min', 'preference_label']


def display_name(name, item_id) -> str:
    """The game's name, or a placeholder with its ID when the name is unknown."""
    return f'Unknown game ({item_id})' if pd.isna(name) else str(name)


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


def backlog_value_text(summary: dict) -> tuple[str, str | None]:
    """The backlog value to show and a note explaining it, from ``backlog_summary``.

    A sum of zero has different causes, so they read differently: nothing is
    unplayed ('–'), no unplayed game has a known price ('Unknown'), or the
    ones with a known price are all free ('$0.00').
    """
    unplayed, unpriced = summary['unplayed_games'], summary['unpriced_unplayed']
    if not unplayed:
        return '–', 'No unplayed games.'
    if unpriced == unplayed:
        return 'Unknown', 'No price data for the unplayed games.'
    notes = []
    if summary['backlog_value'] == 0:
        notes.append('The unplayed games with a known price are all free.')
    if unpriced:
        notes.append(f'{unpriced} unplayed {"game has" if unpriced == 1 else "games have"} no known price and '
                     f'{"is" if unpriced == 1 else "are"} left out.')
    return f'${summary["backlog_value"]:,.2f}', ' '.join(notes) or None


STATUS_FILTERS = ('All', 'Unplayed', 'Played')


def library_table(games: pd.DataFrame, status: str = 'All') -> pd.DataFrame:
    """Owned games for display: item_id, Game, Status, Hours, Price, Genres; ``status`` is a STATUS_FILTERS value.

    Hours and Price stay numeric (NaN when unknown) so the table sorts by them; the page formats them.
    """
    rows = games if status == 'All' else games[games['play_status'] == status.lower()]
    return pd.DataFrame({
        'item_id': rows['item_id'].to_list(),
        'Game': rows['name'].to_list(),
        'Status': rows['play_status'].str.capitalize().to_list(),
        'Hours': (rows['playtime_min'].astype('float64') / 60).to_list(),
        'Price': rows['list_price'].astype(float).to_list(),
        'Genres': [', '.join(g) if len(g) else '–' for g in rows['genres']],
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
