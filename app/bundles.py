"""Bundle Recommendations page logic without Streamlit: which models have bundles, the player's bundles with the fallback to
another model, one bundle's games table, and its price and budget summary. The Bundles page calls these;
tests/test_app_bundles.py tests them.

The ``bundles`` table has one row per bundle game (Track A's format): a bundle is the rows of one
(user_id, model, bundle_rank), in ``position`` order, and position 1 is the anchor. Prices stay floats
here; only ``money`` and the page turn them into text.
"""
from dataclasses import dataclass

import pandas as pd

from app.backlog import display_name
from app.contract import MONEY_TOLERANCE
from app.recommendations import ModelChoices, genres_text, model_choices

GEM_BANDS = ('mid', 'niche')  # lesser-known bands; Track A's and Track B's hidden_gem use the same rule
PREFERRED_BUNDLE_MODEL = 'als_preference_weight_r64_a20_gem4'  # Track A: the Bundles page shows this first
FALLBACK_BUNDLE_MODEL = 'global_popularity'                    # Track A: bundles for almost every player
TABLE_COLUMNS = ['Game', 'Anchor', 'Hidden gem', 'Genres', 'Price', 'Why']
BUNDLE_KEY = ['user_id', 'model', 'bundle_rank']
BUDGET_SOURCE_TEXT = {
    'own_library': 'Budget estimated from your library',
    'all_players': 'Typical player budget (too few paid games in your library to estimate one)',
}
DISCOUNT_NOTE = 'the typical discount of real 3–5 game Steam bundles in our data'


def bundle_choices(models: pd.DataFrame, bundles: pd.DataFrame) -> ModelChoices | None:
    """The picker for the Bundles page: only models that have bundles, in ``models`` order (models missing
    from ``models``, allowed when it is empty, go last by name, labelled with their name). Live 2026 prefers Blend, then ALS + discovery. The historical default is
    PREFERRED_BUNDLE_MODEL when it has bundles, else the ``models`` default when that has some, else the
    first model that has some. None when bundles is empty.
    """
    present = set(bundles['model'])
    if not present:
        return None
    every = model_choices(models)
    known = [m for m in every.names if m in present] if every else []
    names = known + sorted(present - set(known))
    labels = {m: (every.labels[m] if every and m in every.labels else m) for m in names}
    if 'blend_2026' in present:
        default = 'blend_2026'
    elif 'als_2026_discovery' in present:
        default = 'als_2026_discovery'
    elif PREFERRED_BUNDLE_MODEL in present:
        default = PREFERRED_BUNDLE_MODEL
    else:
        default = every.default if every and every.default in present else names[0]
    return ModelChoices(names=names, labels=labels, default=default)


def player_bundles(bundles: pd.DataFrame, user_id: str, model: str) -> pd.DataFrame:
    """The player's bundle rows from one model, in bundle_rank then position order (empty when none)."""
    rows = bundles[(bundles['user_id'] == user_id) & (bundles['model'] == model)]
    return rows.sort_values(['bundle_rank', 'position'], kind='stable').reset_index(drop=True)


def split_bundles(rows: pd.DataFrame) -> list:
    """One frame per bundle (bundle_rank order), each in position order."""
    ordered = rows.sort_values(['bundle_rank', 'position'], kind='stable')
    return [group.reset_index(drop=True) for _, group in ordered.groupby('bundle_rank', sort=True)]


@dataclass(frozen=True)
class ShownBundles:
    model: str            # the model whose bundles are shown
    rows: pd.DataFrame    # their rows, bundle_rank then position order
    fell_back: bool       # the chosen model had none for this player, so ``model`` is another one

    @property
    def bundles(self) -> list:
        return split_bundles(self.rows)


def bundles_to_show(bundles: pd.DataFrame, user_id: str, model: str, choices: ModelChoices) -> ShownBundles:
    """The chosen model's bundles, or else those of another model in ``choices`` that has some for this player:
    FALLBACK_BUNDLE_MODEL first, then the default, then picker order. If none has any, ``rows`` is empty and
    ``fell_back`` is False.
    """
    rows = player_bundles(bundles, user_id, model)
    if rows.empty:
        for other in [FALLBACK_BUNDLE_MODEL, choices.default] + choices.names:
            if other != model and other in choices.names:
                found = player_bundles(bundles, user_id, other)
                if not found.empty:
                    return ShownBundles(other, found, True)
    return ShownBundles(model, rows, False)


def fallback_message(choices: ModelChoices, chosen: str, shown: str, has_list: bool) -> str:
    """Why another model's bundles are shown. ``has_list``: the chosen model has recommendations for the
    player (ALS models need a liked training game; without a list there can be no bundles from them)."""
    if not has_list:
        return (f'**{choices.labels[chosen]}** needs at least one game the player liked in training, '
                f'so these bundles come from **{choices.labels[shown]}**.')
    return (f'**{choices.labels[chosen]}** has no bundles for this player, '
            f'so these come from **{choices.labels[shown]}**.')


def gem_flags(item_ids, games: pd.DataFrame) -> list:
    """For each game, whether it is a hidden gem (popularity_band in GEM_BANDS); unknown games are not."""
    bands = games.set_index('item_id')['popularity_band'].reindex(list(item_ids))
    return bands.isin(GEM_BANDS).tolist()


def bundle_table(bundle: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One bundle's games for display (TABLE_COLUMNS), in position order; Price is the row's list_price."""
    bundle = bundle.sort_values('position', kind='stable')
    ids = bundle['item_id'].tolist()
    info = games.set_index('item_id')[['name', 'genres_clean']].reindex(ids)
    return pd.DataFrame({
        'Game': [display_name(n, i) for n, i in zip(info['name'], ids)],
        'Anchor': (bundle['position'] == 1).tolist(),
        'Hidden gem': gem_flags(ids, games),
        'Genres': [genres_text(g) for g in info['genres_clean']],
        'Price': bundle['list_price'].astype(float).tolist(),
        'Why': bundle['reason_text'].tolist(),
    }, columns=TABLE_COLUMNS)


@dataclass(frozen=True)
class BundleSummary:
    games: int
    gems: int
    list_total: float
    bundle_price: float
    saving: float          # list_total - bundle_price, never below 0
    discount: float        # the bundle's discount, a fraction
    budget_low: float
    budget_high: float
    budget_source: str     # own_library | all_players
    widened: bool          # the band was widened to find this bundle
    fits: bool             # bundle_price is at most budget_high (a cheaper bundle still fits)
    over_by: float         # how far bundle_price is above budget_high; 0 when it fits
    under_by: float        # how far bundle_price is below budget_low; 0 when it is not
    bundle_reason: str | None


def summarize(bundle: pd.DataFrame, games: pd.DataFrame) -> BundleSummary:
    first = bundle.iloc[0]
    total, price = float(first['list_total']), float(first['bundle_price'])
    low, high = float(first['budget_low']), float(first['budget_high'])
    fits = price <= high + MONEY_TOLERANCE
    under = price < low - MONEY_TOLERANCE
    reason = first['bundle_reason']
    return BundleSummary(
        games=len(bundle), gems=int(sum(gem_flags(bundle['item_id'], games))),
        list_total=total, bundle_price=price, saving=max(round(total - price, 2), 0.0),
        discount=float(first['discount']), budget_low=low, budget_high=high,
        budget_source=str(first['budget_source']), widened=bool(first['budget_widened']),
        fits=fits, over_by=0.0 if fits else round(price - high, 2), under_by=round(low - price, 2) if under else 0.0,
        bundle_reason=None if pd.isna(reason) or not str(reason).strip() else str(reason))


def money(value: float) -> str:
    """$12.34; whole dollars without cents ($20) for budget edges and round prices."""
    return f'${value:,.0f}' if float(value).is_integer() else f'${value:,.2f}'


def budget_range(summary: BundleSummary) -> str:
    if summary.budget_low <= 0:
        return f'up to {money(summary.budget_high)}'
    return f'{money(summary.budget_low)}–{money(summary.budget_high)}'


def budget_text(summary: BundleSummary) -> str:
    """One line on the budget: the range, whether the bundle fits, and whether the band was widened
    (plain text; see ``markdown_safe``)."""
    band = budget_range(summary)
    widened = 'Budget widened to find a bundle: ' if summary.widened else ''
    if not summary.fits:
        return f'⚠️ {widened}{money(summary.over_by)} over the budget ({band})'
    if summary.widened and summary.under_by:
        return f'ℹ️ {widened}{money(summary.under_by)} below the budget ({band})'
    if summary.widened:
        return f'✅ Fits the budget ({band}); the budget was widened while building it'
    return f'✅ Fits the budget ({band})'


def budget_source_text(summary: BundleSummary) -> str:
    return BUDGET_SOURCE_TEXT.get(summary.budget_source, 'Budget')


def discount_text(summary: BundleSummary) -> str:
    return f'🏷️ {summary.discount:.0%} bundle discount'


def markdown_safe(text: str) -> str:
    """Escape what Streamlit markdown would format: $...$ is LaTeX, and *, _, `, [, ], ~ are markdown
    (game names inside bundle_reason can hold any of them)."""
    for char in '\\$*_`[]~':
        text = text.replace(char, '\\' + char)
    return text


def bundle_heading(rank: int, summary: BundleSummary) -> str:
    gems = f' · 💎 {summary.gems} hidden gem{"s" if summary.gems != 1 else ""}' if summary.gems else ''
    return f'Bundle {rank} · {summary.games} games{gems}'
