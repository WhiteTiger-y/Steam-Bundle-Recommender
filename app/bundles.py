"""Bundles page logic without Streamlit: which models have bundles, the player's bundles with the fallback to
another model, one bundle's games table, and its price and budget summary. The Bundles page calls these;
tests/test_app_bundles.py tests them.

Prices stay floats here (NaN when unknown); only ``money`` and the page turn them into text.
"""
from dataclasses import dataclass

import pandas as pd

from app.backlog import display_name
from app.contract import MONEY_TOLERANCE
from app.recommendations import ModelChoices, genres_text, model_choices

GEM_BANDS = ('mid', 'niche')  # lesser-known bands; Track B's hidden_gem reason uses the same rule
TABLE_COLUMNS = ['Game', 'Hidden gem', 'Genres', 'Price', 'Why']


def bundle_choices(models: pd.DataFrame, bundles: pd.DataFrame) -> ModelChoices | None:
    """The picker for the Bundles page: only models that have bundles, in ``models`` order (models missing
    from ``models``, allowed when it is empty, go last by name, labelled with their name). The default is the
    ``models`` default when it has bundles, else the first model that has some. None when bundles is empty.
    """
    present = set(bundles['model'])
    if not present:
        return None
    every = model_choices(models)
    known = [m for m in every.names if m in present] if every else []
    names = known + sorted(present - set(known))
    labels = {m: (every.labels[m] if every and m in every.labels else m) for m in names}
    default = every.default if every and every.default in present else names[0]
    return ModelChoices(names=names, labels=labels, default=default)


def player_bundles(bundles: pd.DataFrame, user_id: str, model: str) -> pd.DataFrame:
    """The player's bundles from one model, in bundle_rank order (empty when there are none)."""
    rows = bundles[(bundles['user_id'] == user_id) & (bundles['model'] == model)]
    return rows.sort_values('bundle_rank', kind='stable').reset_index(drop=True)


@dataclass(frozen=True)
class ShownBundles:
    model: str            # the model whose bundles are shown
    rows: pd.DataFrame    # rows of bundles, bundle_rank order
    fell_back: bool       # the chosen model had none for this player, so ``model`` is another one


def bundles_to_show(bundles: pd.DataFrame, user_id: str, model: str, choices: ModelChoices) -> ShownBundles:
    """The chosen model's bundles, or else those of another model in ``choices`` (the default first, then
    picker order) that has some for this player. If none has any, ``rows`` is empty and ``fell_back`` is False.
    """
    rows = player_bundles(bundles, user_id, model)
    if rows.empty:
        for other in [choices.default] + choices.names:
            if other != model:
                found = player_bundles(bundles, user_id, other)
                if not found.empty:
                    return ShownBundles(other, found, True)
    return ShownBundles(model, rows, False)


def fallback_message(choices: ModelChoices, chosen: str, shown: str) -> str:
    return (f'**{choices.labels[chosen]}** has no bundles for this player. '
            f'Showing bundles from **{choices.labels[shown]}** instead.')


def gem_flags(item_ids, games: pd.DataFrame) -> list:
    """For each game, whether it is a hidden gem (popularity_band in GEM_BANDS); unknown games are not."""
    bands = games.set_index('item_id')['popularity_band'].reindex(list(item_ids))
    return bands.isin(GEM_BANDS).tolist()


def bundle_table(bundle: pd.Series, games: pd.DataFrame) -> pd.DataFrame:
    """One bundle's games for display (TABLE_COLUMNS), in the bundle's order.

    Price is a float (0 when free), NaN when not known; the contract
    guarantees bundled games have a price, but a game missing from games
    still shows rather than failing.
    """
    ids = list(bundle['item_ids'])
    info = games.set_index('item_id')[['name', 'genres_clean', 'list_price', 'can_price']].reindex(ids)
    prices = info['list_price'].where(info['can_price'].eq(True))
    return pd.DataFrame({
        'Game': [display_name(n, i) for n, i in zip(info['name'], ids)],
        'Hidden gem': gem_flags(ids, games),
        'Genres': [genres_text(g) for g in info['genres_clean']],
        'Price': prices.astype(float).to_list(),
        'Why': list(bundle['reasons']),
    }, columns=TABLE_COLUMNS)


@dataclass(frozen=True)
class BundleSummary:
    games: int
    gems: int
    list_total: float
    bundle_price: float
    saving: float          # list_total - bundle_price, never below 0
    saving_share: float    # saving / list_total; 0 when list_total is 0
    budget_low: float
    budget_high: float
    fits: bool             # bundle_price is at most budget_high (a cheaper bundle still fits)
    over_by: float         # how far bundle_price is above budget_high; 0 when it fits


def summarize(bundle: pd.Series, games: pd.DataFrame) -> BundleSummary:
    total, price = float(bundle['list_total']), float(bundle['bundle_price'])
    low, high = float(bundle['budget_low']), float(bundle['budget_high'])
    saving = max(round(total - price, 2), 0.0)
    fits = price <= high + MONEY_TOLERANCE
    return BundleSummary(
        games=len(bundle['item_ids']), gems=int(sum(gem_flags(bundle['item_ids'], games))),
        list_total=total, bundle_price=price, saving=saving, saving_share=saving / total if total > 0 else 0.0,
        budget_low=low, budget_high=high, fits=fits, over_by=0.0 if fits else round(price - high, 2))


def money(value: float) -> str:
    """$12.34; whole dollars without cents ($20) for budget edges and round prices."""
    return f'${value:,.0f}' if float(value).is_integer() else f'${value:,.2f}'


def budget_range(summary: BundleSummary) -> str:
    if summary.budget_low <= 0:
        return f'up to {money(summary.budget_high)}'
    return f'{money(summary.budget_low)}–{money(summary.budget_high)}'


def budget_text(summary: BundleSummary) -> str:
    """One line on the budget: the range and whether the bundle fits (plain text; see ``markdown_safe``)."""
    if summary.fits:
        return f'✅ Fits the budget ({budget_range(summary)})'
    return f'⚠️ {money(summary.over_by)} over the budget ({budget_range(summary)})'


def markdown_safe(text: str) -> str:
    """Escape dollar signs: Streamlit markdown reads $...$ as LaTeX."""
    return text.replace('$', r'\$')


def bundle_heading(rank: int, summary: BundleSummary) -> str:
    gems = f' · 💎 {summary.gems} hidden gem{"s" if summary.gems != 1 else ""}' if summary.gems else ''
    return f'Bundle {rank} · {summary.games} games{gems}'
