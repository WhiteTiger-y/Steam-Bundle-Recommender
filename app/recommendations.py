"""Recommendations page logic without Streamlit: the model picker, a player's list with the fallback to the
default model, and the table shown. The Recommendations page calls these; tests/test_app_recommendations.py
tests them.
"""
from dataclasses import dataclass

import pandas as pd

from app.backlog import display_name

TOP_N = 20
GENRE_MODEL = 'genre_popularity'  # Track B's model name (<run>/models/chosen_models.json)
NO_GENRE_PROFILE = 'No genre profile yet (no played games), so this is the overall popular list.'
POPULARITY_ONLY_TIERS = {
    'no_games': 'This player owns no games, so every list is popularity only.',
    'unplayed_library': 'This player has not played any of their games yet, so every list is popularity only.',
}
TABLE_COLUMNS = ['Rank', 'Game', 'Hidden gem', 'Genres', 'Price', 'Why']


@dataclass(frozen=True)
class ModelChoices:
    names: list    # model names in picker order (position)
    labels: dict   # model name -> display label
    default: str   # the is_default model (the first one if none is marked)

    def index_of_default(self) -> int:
        return self.names.index(self.default)


def model_choices(models: pd.DataFrame) -> ModelChoices | None:
    """The picker's models from the ``models`` table, in position order; None when the table is empty."""
    if models.empty:
        return None
    ordered = models.sort_values(['position', 'model'], kind='stable')
    names = ordered['model'].tolist()
    defaults = ordered.loc[ordered['is_default'].eq(True), 'model'].tolist()
    return ModelChoices(names=names, labels=dict(zip(ordered['model'], ordered['label'])),
                        default=defaults[0] if defaults else names[0])


def player_list(recs: pd.DataFrame, user_id: str, model: str, top: int = TOP_N) -> pd.DataFrame:
    """The player's list from one model, best first, at most ``top`` rows (empty when there is none)."""
    rows = recs[(recs['user_id'] == user_id) & (recs['model'] == model)]
    return rows.sort_values('rank', kind='stable').head(top).reset_index(drop=True)


@dataclass(frozen=True)
class ShownList:
    model: str            # the model whose list is shown
    rows: pd.DataFrame    # rows of recommendations, best first
    fell_back: bool       # the chosen model had no list, so the default model's list is shown


def list_to_show(recs: pd.DataFrame, user_id: str, model: str, default: str, top: int = TOP_N) -> ShownList:
    """The chosen model's list, or the default model's when the chosen one has none for this player.

    The ALS models have lists only for players with a liked training game
    (docs/data_contract.md, recommendations); everyone has a default list. If
    the default has none either, ``rows`` is empty and ``fell_back`` is False.
    """
    rows = player_list(recs, user_id, model, top)
    if rows.empty and model != default:
        fallback = player_list(recs, user_id, default, top)
        if not fallback.empty:
            return ShownList(default, fallback, True)
    return ShownList(model, rows, False)


def fallback_message(choices: ModelChoices, chosen: str) -> str:
    return (f'**{choices.labels[chosen]}** has no list for this player: it needs at least one game they liked '
            f'in training. Showing **{choices.labels[choices.default]}** instead.')


def tier_note(tier: str) -> str | None:
    """One line for tiers whose lists are popularity only (no played games), else None."""
    return POPULARITY_ONLY_TIERS.get(tier)


def genre_note(model: str, player_genres: pd.DataFrame, user_id: str) -> str | None:
    """For the genre-popularity list of a player without genre scores (Track B gives them the overall
    popular list), a note saying so; else None."""
    if model != GENRE_MODEL or (player_genres['user_id'] == user_id).any():
        return None
    return NO_GENRE_PROFILE


def _genres_text(genres) -> str:
    if genres is None or isinstance(genres, float) or len(genres) == 0:
        return '–'
    return ', '.join(str(g) for g in genres)


def list_table(rows: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """The list for display (TABLE_COLUMNS): rank, game name, hidden gem (bool), genres, price, reason.

    Price is a float (0 when free), NaN when not known (can_price false or
    the game missing from games); numeric so the table sorts by it.
    """
    info = games[['item_id', 'name', 'genres_clean', 'list_price', 'can_price']]
    joined = rows[['rank', 'item_id', 'reason_type', 'reason_text']].merge(info, on='item_id', how='left',
                                                                           validate='many_to_one')
    prices = joined['list_price'].where(joined['can_price'].eq(True))
    return pd.DataFrame({
        'Rank': joined['rank'].astype(int).to_list(),
        'Game': [display_name(n, i) for n, i in zip(joined['name'], joined['item_id'])],
        'Hidden gem': (joined['reason_type'] == 'hidden_gem').to_list(),
        'Genres': [_genres_text(g) for g in joined['genres_clean']],
        'Price': prices.astype(float).to_list(),
        'Why': joined['reason_text'].to_list(),
    }, columns=TABLE_COLUMNS)


def gem_count(rows: pd.DataFrame) -> int:
    return int((rows['reason_type'] == 'hidden_gem').sum())
