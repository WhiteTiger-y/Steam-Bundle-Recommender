"""The store look: CSS and HTML cards, without Streamlit. Pages pass the returned strings to ``st.html``.

The style is inspired by the Steam store (dark blue, capsule images, green discount blocks) but uses our own
logo and no Valve artwork other than each game's store image. Those load in the browser from Steam's public
image server by app ID; nothing is copied into the repository. Every tile also holds the game's name
underneath the image, so a game without an image (or a browser without internet) shows its name instead.

Every piece of data (game names, reasons, IDs) is escaped here; callers pass plain text.
"""
from collections import Counter
from dataclasses import dataclass
from html import escape

import pandas as pd

from app.bundles import (BundleSummary, budget_source_text, budget_text, bundle_table, money)
from app.recommendations import list_table

IMAGE_URL = 'https://cdn.cloudflare.steamstatic.com/steam/apps/{item_id}/header.jpg'


@dataclass(frozen=True)
class GameView:
    """One game as a card or row shows it."""
    item_id: str
    name: str
    genres: str = ''
    price: float | None = None   # None or NaN: unknown; 0: free
    why: str = ''
    anchor: bool = False
    gem: bool = False
    rank: int | None = None


# ---------------------------------------------------------------------------
# From tables to GameView

def display_reasons(rows: pd.DataFrame, games: pd.DataFrame) -> list:
    """Explain ALS proximity without implying that a particular title caused the pick."""
    names = games.set_index('item_id')['name']
    reasons = []
    for row in rows.itertuples():
        if row.reason_type in ('similar_players', 'hidden_gem'):
            match = names.get(row.because_item_id)
            reasons.append(f'Similar play patterns to {match} in your library.' if pd.notna(match)
                           else 'Suggested by ALS based on play patterns across libraries.')
        elif row.reason_type == 'popular' and hasattr(row, 'bundle_rank'):
            reasons.append('Selected by play count within its popularity group.')
        else:
            reasons.append(row.reason_text)
    return reasons


def display_genres(table, ids, games):
    if 'release_year' in games:
        years = games.set_index('item_id').release_year
        table['Genres'] = [f'{year} · {genre}' if pd.notna(year) else genre
                           for year, genre in zip(ids.map(years), table['Genres'])]


def bundle_games(bundle: pd.DataFrame, games: pd.DataFrame) -> list:
    """One bundle's games in position order (app.bundles.bundle_table, plus the item IDs)."""
    bundle = bundle.sort_values('position', kind='stable')
    ids = bundle['item_id']
    table = bundle_table(bundle, games).assign(Why=display_reasons(bundle, games))
    display_genres(table, ids, games)
    return [GameView(item_id=str(i), name=r['Game'], genres=r['Genres'], price=r['Price'], why=r['Why'],
                     anchor=bool(r['Anchor']), gem=bool(r['Hidden gem']))
            for i, r in zip(ids, table.to_dict('records'))]


def recommended_games(rows: pd.DataFrame, games: pd.DataFrame) -> list:
    """A recommendation list in its order (app.recommendations.list_table, plus the item IDs)."""
    table = list_table(rows, games).assign(Why=display_reasons(rows, games))
    display_genres(table, rows.item_id, games)
    return [GameView(item_id=str(i), name=r['Game'], genres=r['Genres'], price=r['Price'], why=r['Why'],
                     gem=bool(r['Hidden gem']), rank=int(r['Rank']))
            for i, r in zip(rows['item_id'], table.to_dict('records'))]


# ---------------------------------------------------------------------------
# Small pieces

def image_url(item_id: str, images: bool = True) -> str | None:
    """The store image of a Steam app ID; None when images are off (mock games have made-up IDs)."""
    item_id = str(item_id)
    return IMAGE_URL.format(item_id=item_id) if images and item_id.isascii() and item_id.isdigit() else None


def tile(game: GameView, images: bool) -> str:
    """The game's image over a plain tile with its name (seen when there is no image)."""
    url = image_url(game.item_id, images)
    picture = f'<span class="sb-img" style="background-image:url({url})"></span>' if url else ''
    return f'<div class="sb-tile" aria-hidden="true"><span class="sb-tile-name">{escape(game.name)}</span>{picture}</div>'


def price_text(price: float | None) -> str:
    if price is None or pd.isna(price):
        return 'Price unknown'
    return 'Free' if price == 0 else f'${price:,.2f}'


def tags(game: GameView) -> str:
    out = ''
    if game.anchor:
        out += '<span class="sb-tag sb-anchor" title="The well-known game the bundle is built around">Anchor</span>'
    if game.gem:
        out += '<span class="sb-tag sb-gem" title="A lesser-known game, outside the most-played ones">Discovery pick</span>'
    return out


def price_block(summary: BundleSummary) -> str:
    """Discount badge, crossed-out list total and bundle price."""
    return ('<div class="sb-price">'
            f'<span class="sb-discount">-{summary.discount:.0%}</span>'
            '<span class="sb-amounts">'
            f'<s aria-label="List total">{escape(price_text(summary.list_total))}</s>'
            f'<b aria-label="Bundle price">{escape(price_text(summary.bundle_price))}</b></span></div>')


def _without_icon(text: str) -> str:
    """budget_text starts with a status emoji; the card shows the status by color and words instead."""
    return text.split(' ', 1)[1] if ' ' in text and not text[0].isascii() else text


# ---------------------------------------------------------------------------
# Cards, rows and shelves

def game_row(game: GameView, images: bool) -> str:
    rank = f'<span class="sb-rank">{game.rank}</span>' if game.rank is not None else ''
    return (f'<div class="sb-row" role="listitem">{rank}{tile(game, images)}'
            f'<div class="sb-info"><div class="sb-name">{escape(game.name)}{tags(game)}</div>'
            f'<div class="sb-genres">{escape(game.genres)}</div>'
            f'<div class="sb-why">{escape(game.why)}</div></div>'
            f'<div class="sb-row-price">{escape(price_text(game.price))}</div></div>')


def game_rows(games: list, images: bool) -> str:
    return f'<div role="list">{"".join(game_row(g, images) for g in games)}</div>'


def bundle_card(rank: int, games: list, summary: BundleSummary, images: bool, tier=None) -> str:
    """A whole bundle: its games, why they go together, the budget and the price."""
    counts = Counter(g for game in games for g in game.genres.split(' · ', 1)[-1].split(', ') if g and g != '–')
    theme = ' & '.join(g for g, _ in counts.most_common(2))
    title = f'Bundle {rank}' + (f' · {escape(theme)}' if theme else '')
    gems = f' · {summary.gems} discovery pick{"s" if summary.gems != 1 else ""}' if summary.gems else ''
    together = (f'<div class="sb-together"><b>Why these go together</b>{escape(summary.bundle_reason)}</div>'
                if summary.bundle_reason else '')
    status = 'sb-ok' if summary.fits and not summary.widened else 'sb-warn'
    headline = _without_icon(budget_text(summary))
    note = budget_source_text(summary)
    if tier:
        status = 'sb-ok'
        headline = f'{tier} · {money(summary.bundle_price / summary.games)} per game'
        note = 'Average price after the simulated discount'
    return (f'<section class="sb-card"><h3>{title}<small>{summary.games} games{gems}</small></h3>'
            f'<div class="sb-buy"><div><div class="{status}">{escape(headline)}</div>'
            f'<div class="sb-note">{escape(note)}</div></div>'
            f'<div class="sb-buy-right"><span class="sb-note">You save {escape(money(summary.saving))}</span>'
            f'{price_block(summary)}</div></div>'
            f'{together}{game_rows(games, images)}</section>')


def bundle_hero(games: list, summary: BundleSummary, images: bool) -> str:
    """The large banner on the Featured page: the first bundle, led by its anchor game."""
    first, rest = games[0], games[1:]
    small = ''.join(f'<div class="sb-mini">{tile(g, images)}<span>{escape(g.name)}</span></div>' for g in rest)
    return (f'<section class="sb-hero"><div class="sb-hero-main">{tile(first, images)}'
            '<div class="sb-hero-text"><div><div class="sb-kicker">Top bundle for this player</div>'
            f'<h2>{escape(first.name)} <small>+ {len(rest)} more</small></h2></div>{price_block(summary)}</div></div>'
            f'<div class="sb-hero-side"><div class="sb-minis">{small}</div></div></section>')


def shelf(games: list, images: bool) -> str:
    """A row of game cards."""
    cards = ''.join(f'<div class="sb-item">{tile(g, images)}<div class="sb-item-text">'
                    f'<div class="sb-name">{escape(g.name)}</div><div class="sb-genres">{escape(g.genres)}</div>'
                    f'<div class="sb-item-foot"><span>{tags(g)}</span><span>{escape(price_text(g.price))}</span></div>'
                    '</div></div>' for g in games)
    return f'<div class="sb-shelf">{cards}</div>'


def intro(title: str, text: str) -> str:
    """A banner with a heading and plain text."""
    return f'<section class="sb-intro"><h2>{escape(title)}</h2><p>{escape(text)}</p></section>'


def findings(items: list) -> str:
    """Key findings as tiles; ``items``: (heading, big value, sentence)."""
    tiles = ''.join(f'<div class="sb-finding"><div class="sb-kicker">{escape(head)}</div>'
                    f'<div class="sb-big">{escape(value)}</div><p>{escape(text)}</p></div>'
                    for head, value, text in items)
    return f'<div class="sb-findings">{tiles}</div>'


def strip(mock: bool) -> str:
    """The thin line under the menu: what this is, and whether the data is made up."""
    note = '<b>Mock data: made-up players and games</b> · ' if mock else ''
    return f'<div class="sb-strip">{note}Student project, not affiliated with Valve or Steam</div>'


CSS = """<style>
.stApp { background: linear-gradient(180deg, #1b2838 0%, #17212e 100%) fixed; }
[data-testid="stHeader"] { background: #171a21; }
.block-container { max-width: 1120px; padding-top: 4.5rem; }
[data-testid="stHeading"] h1 { font-size: 32px; padding: 0 0 10px; }
/* Streamlit puts menu sections after single pages; Store goes first. */
[data-testid="stTopNav"] > div:has([data-testid="stTopNavSection"]) { order: -1 !important; }
.sb-strip { font-size: 12px; color: #a9b9c9; text-align: right; }
.sb-strip b { color: #e5c07b; }
.sb-tile { position: relative; overflow: hidden; aspect-ratio: 460 / 215; border-radius: 2px;
  background: linear-gradient(135deg, #2a475e, #1b3a52); display: flex; align-items: center; justify-content: center; }
.sb-tile-name { padding: 4px 8px; font-size: 12px; line-height: 1.2; text-align: center; color: #c7d5e0; overflow: hidden; }
.sb-img { position: absolute; inset: 0; background-size: cover; background-position: center; }
.sb-card { background: #16202d; border: 1px solid #2a3f54; border-radius: 4px; padding: 14px 18px 10px; margin-bottom: 8px; }
.sb-card h3 { margin: 0 0 12px; padding: 0; font-size: 21px; color: #fff; font-weight: 600; }
.sb-card h3 small, .sb-hero h2 small { margin-left: 10px; font-size: 14px; font-weight: 400; color: #a9b9c9; }
.sb-row { display: flex; align-items: center; gap: 14px; padding: 8px; margin: 0 0 4px; background: #1d2d3f; border-radius: 2px; }
.sb-row:hover, .sb-item:hover { background: #274059; }
.sb-row .sb-tile { flex: 0 0 136px; }
.sb-rank { flex: 0 0 24px; text-align: right; color: #a9b9c9; font-size: 15px; }
.sb-info { flex: 1; min-width: 0; }
.sb-name { color: #fff; font-size: 15px; font-weight: 600; overflow-wrap: anywhere; }
.sb-genres { color: #a9b9c9; font-size: 12px; margin-top: 2px; }
.sb-why { color: #b8c6d4; font-size: 14px; margin-top: 4px; }
.sb-row-price { flex: 0 0 auto; color: #c7d5e0; font-size: 14px; white-space: nowrap; }
.sb-tag { display: inline-block; margin-left: 8px; padding: 1px 7px; border-radius: 2px; font-size: 11px; font-weight: 600; vertical-align: 1px; }
.sb-anchor { background: #2f5f80; color: #d6ecfb; }
.sb-gem { background: #57427e; color: #ece2ff; }
.sb-together { margin: 0 0 10px; padding: 10px 12px; border-left: 3px solid #66c0f4; background: #1a2b3c; font-size: 13px; color: #c7d5e0; }
.sb-together b { display: block; color: #66c0f4; font-size: 12px; margin-bottom: 2px; }
.sb-buy { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
  margin: 0 -18px 10px; padding: 12px 18px; background: #101822; border-radius: 0 0 4px 4px; }
.sb-buy-right { display: flex; align-items: center; gap: 12px; }
.sb-ok { color: #a4d007; font-size: 14px; } .sb-warn { color: #e5c07b; font-size: 14px; }
.sb-note { color: #a9b9c9; font-size: 12px; }
.sb-price { display: inline-flex; align-items: stretch; background: #000; border-radius: 2px; overflow: hidden; }
.sb-discount { display: flex; align-items: center; padding: 4px 8px; background: #4c6b22; color: #beee11; font-size: 22px; font-weight: 700; }
.sb-amounts { display: flex; flex-direction: column; padding: 4px 10px; text-align: right; line-height: 1.25; }
.sb-amounts s { color: #a9b9c9; font-size: 12px; } .sb-amounts b { color: #beee11; font-size: 16px; font-weight: 600; }
.sb-hero { display: flex; flex-wrap: wrap; background: #0f1922; border-radius: 4px; overflow: hidden; box-shadow: 0 4px 18px rgba(0,0,0,.45); }
.sb-hero-main { flex: 3 1 420px; } .sb-hero-main > .sb-tile { border-radius: 0; }
.sb-hero-main > .sb-tile > .sb-tile-name { font-size: 26px; }
.sb-hero-text { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 14px 18px; }
.sb-hero .sb-hero-text h2 { margin: 2px 0 0; }
.sb-hero-side { flex: 2 1 320px; padding: 18px; display: flex; align-items: center; } .sb-hero-side .sb-minis { min-width: 0; flex: 1; }
.sb-hero h2, .sb-intro h2 { margin: 4px 0 14px; padding: 0; font-size: 24px; color: #fff; font-weight: 600; }
.sb-kicker { color: #66c0f4; font-size: 13px; font-weight: 600; }
.sb-minis { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.sb-mini > span { display: block; margin-top: 3px; font-size: 12px; color: #c7d5e0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sb-shelf { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
.sb-item { background: #16202d; border-radius: 3px; overflow: hidden; display: flex; flex-direction: column; }
.sb-item-text { padding: 9px 10px; flex: 1; display: flex; flex-direction: column; }
.sb-item-foot { display: flex; justify-content: space-between; align-items: end; margin-top: auto; padding-top: 8px; font-size: 13px; color: #c7d5e0; }
.sb-item-foot .sb-tag { margin-left: 0; }
.sb-intro { background: linear-gradient(100deg, #2a475e, #1a2c3d); border-radius: 4px; padding: 22px 24px; }
.sb-intro h2 { margin: 0 0 8px; } .sb-intro p { margin: 0; max-width: 78ch; color: #d3dee8; font-size: 15px; line-height: 1.55; }
.sb-findings { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
.sb-finding { background: #16202d; border: 1px solid #2a3f54; border-radius: 4px; padding: 16px; }
.sb-big { margin: 4px 0 8px; font-size: 24px; font-weight: 700; color: #fff; }
.sb-finding p { margin: 0; font-size: 14px; line-height: 1.5; color: #c7d5e0; }
.sb-player { font-size: 14px; color: #c7d5e0; } .sb-player b { color: #66c0f4; }
@media (max-width: 900px) { .sb-shelf { grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); } }
@media (max-width: 640px) { .sb-row { flex-wrap: wrap; } .sb-row .sb-tile { flex-basis: 110px; } }
</style>"""
