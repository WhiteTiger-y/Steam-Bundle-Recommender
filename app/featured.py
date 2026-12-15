"""Featured page logic without Streamlit: which games fill its rows."""
import pandas as pd

from app.backlog import display_name
from app.bundles import FALLBACK_BUNDLE_MODEL, PREFERRED_BUNDLE_MODEL
from app.recommendations import genres_text, player_list
from app.ui import GameView

SHELF_SIZE = 5


def catalog_shelf(games: pd.DataFrame, bands: list, size: int = SHELF_SIZE) -> list:
    """The most-played recommendable games of some popularity bands (no player needed), as GameViews."""
    rows = games[games['can_recommend'] & games['popularity_band'].isin(bands)]
    rows = rows.sort_values(['train_players', 'item_id'], ascending=[False, True], kind='stable').head(size)
    return [GameView(item_id=str(r['item_id']), name=display_name(r['name'], r['item_id']),
                     genres=genres_text(r['genres_clean']), price=r['list_price'] if r['can_price'] else None)
            for r in rows.to_dict('records')]


def gem_picks(recs: pd.DataFrame, user_id: str, skip=(), size: int = SHELF_SIZE) -> pd.DataFrame:
    """The player's best hidden gems from the gem-boosted model's list, leaving out the games in ``skip``."""
    model = 'als_2026_discovery' if 'als_2026_discovery' in set(recs.model) else PREFERRED_BUNDLE_MODEL
    rows = player_list(recs, user_id, model)
    return rows[(rows['reason_type'] == 'hidden_gem') & ~rows['item_id'].isin(list(skip))].head(size)


def demo_players(profile: pd.DataFrame, bundles: pd.DataFrame) -> dict:
    """Stable examples from this export, preferring first bundles with a co-play explanation."""
    first = bundles[(bundles['position'] == 1) & (bundles['bundle_rank'] == 1)]
    options = first.merge(profile[['user_id', 'user_tier', 'library_played_games']], on='user_id')
    options = options.assign(explained=options['bundle_reason'].notna())
    examples = {}
    for tier, label in [('warm', 'Experienced player'), ('medium', 'Casual player'), ('no_games', 'New player')]:
        model = FALLBACK_BUNDLE_MODEL if tier == 'no_games' else PREFERRED_BUNDLE_MODEL
        pool = options[(options['user_tier'] == tier) & (options['model'] == model)]
        if not pool.empty:
            # Avoid extreme budgets and histories in the opening example.
            target = pool['budget_high'].quantile(0.25 if tier == 'medium' else 0.5)
            pool = pool.assign(budget_gap=(pool['budget_high'] - target).abs(),
                               history_gap=(pool['library_played_games'] - pool['library_played_games'].median()).abs())
            ordered = pool.sort_values(['budget_widened', 'explained', 'budget_gap', 'history_gap', 'user_id'],
                                       ascending=[True, False, True, True, True])
            examples[label] = ordered['user_id'].iat[0]
    return examples
