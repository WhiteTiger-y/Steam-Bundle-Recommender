"""Player lookup logic without Streamlit: filtering, random picks and the profile summary.

The pages call these; ``tests/test_app_players.py`` tests them on the mock data.
"""
import random

import pandas as pd

from app.contract import USER_TIERS
from app.settings import user_tier_edges


def tier_descriptions(edges: tuple[int, int] | None = None) -> dict:
    """One sentence per tier; cold/medium/warm follow user_tier_edges (from settings when not given)."""
    low, high = user_tier_edges() if edges is None else edges
    return {
        'no_games': 'Owns no games.',
        'unplayed_library': 'Owns games but has played none of them.',
        'cold': f'Has played fewer than {low} games.',
        'medium': f'Has played {low} to {high - 1} games.',
        'warm': f'Has played {high} games or more.',
    }


def filter_players(profile: pd.DataFrame, tiers=None, query: str = '') -> pd.DataFrame:
    """Players in any of ``tiers`` (all when empty) whose ID contains ``query`` (case ignored), sorted by ID."""
    rows = profile
    if tiers:
        rows = rows[rows['user_tier'].isin(list(tiers))]
    query = query.strip().lower()
    if query:
        rows = rows[rows['user_id'].str.contains(query, regex=False)]
    return rows.sort_values('user_id', kind='stable')


def random_player(user_ids, current: str | None = None, rng: random.Random | None = None) -> str | None:
    """A random ID from ``user_ids``, other than ``current`` when there is a choice; None when empty."""
    ids = list(user_ids)
    if len(ids) > 1 and current in ids:
        ids.remove(current)
    if not ids:
        return None
    return (rng or random).choice(ids)


def find_player(profile: pd.DataFrame, user_id: str | None) -> pd.Series | None:
    """The player_profile row for ``user_id``, or None if there is no such player."""
    if not user_id:
        return None
    rows = profile[profile['user_id'] == user_id]
    return rows.iloc[0] if len(rows) else None


def player_summary(row: pd.Series, edges: tuple[int, int] | None = None) -> dict:
    """What the lookup page shows for one player_profile row (``edges``: user_tier_edges, from settings by default).

    ``unknown_games`` are owned games whose playtime is unknown (neither played
    nor unplayed). ``backlog_share`` and ``eval_group`` are None when null.
    ``note`` explains an empty or unplayed library, else it is None.
    """
    owned = int(row['library_owned_games'])
    played = int(row['library_played_games'])
    unplayed = int(row['library_unplayed_games'])
    share = row['backlog_share']
    group = row['eval_group']
    tier = row['user_tier']
    note = None
    if tier == 'no_games':
        note = 'This player owns no games, so there is no library or backlog to show.'
    elif tier == 'unplayed_library':
        note = ('This player owns games but has played none of them, '
                'so there is no play history to learn their taste from.')
    return {
        'user_id': row['user_id'],
        'tier': tier,
        'tier_description': tier_descriptions(edges)[tier],
        'owned_games': owned,
        'played_games': played,
        'unplayed_games': unplayed,
        'unknown_games': owned - played - unplayed,
        'backlog_share': None if pd.isna(share) else float(share),
        'eval_group': None if pd.isna(group) else str(group),
        'note': note,
    }


def tier_counts(profile: pd.DataFrame) -> pd.Series:
    """Players per tier, in USER_TIERS order (0 for missing tiers)."""
    return profile['user_tier'].value_counts().reindex(list(USER_TIERS), fill_value=0)
