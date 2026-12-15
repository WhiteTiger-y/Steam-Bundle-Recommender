"""Featured: the store's start page. The chosen player's best bundle as a banner, then rows of recommended games
and hidden gems; without a player, the most-played games and some lesser-known ones.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from app.bundles import bundle_choices, bundles_to_show, summarize  # noqa: E402
from app.components import BUNDLES_PAGE, RECS_PAGE, player_bar, show_images  # noqa: E402
from app.data import choose_player, chosen_player, load_or_stop  # noqa: E402
from app.featured import SHELF_SIZE, catalog_shelf, demo_players, gem_picks  # noqa: E402
from app.recommendations import list_to_show, model_choices  # noqa: E402

st.title('Featured')
bundles = load_or_stop('bundles')
examples = demo_players(load_or_stop('player_profile', live=False), load_or_stop('bundles', live=False))
if examples:
    if chosen_player() is None:
        choose_player(next(iter(examples.values())))
    for col, (label, uid) in zip(st.columns(len(examples)), examples.items()):
        col.button(label, on_click=choose_player, args=(uid,), width='stretch',
                   type='primary' if uid == chosen_player() else 'secondary')
row = player_bar()
games = load_or_stop('games')
images = show_images()

if row is None:
    st.html(ui.intro('Game bundles picked for one player',
                     'Each bundle has 3-5 games: one well-known game the player is likely to want, plus lesser-known '
                     'games that match their taste, within an estimated budget. Choose a player to '
                     'see theirs.'))
    st.markdown('#### Most played')
    st.html(ui.shelf(catalog_shelf(games, ['popular']), images))
    st.markdown('#### Lesser-known games')
    st.html(ui.shelf(catalog_shelf(games, ['mid', 'niche']), images))
    st.stop()

player_id = row['user_id']
models, recs = load_or_stop('models'), load_or_stop('recommendations')

with_bundles = bundle_choices(models, bundles)
if with_bundles is not None:
    shown = bundles_to_show(bundles, player_id, with_bundles.default, with_bundles)
    if shown.bundles:
        if shown.fell_back or not row['library_played_games']:
            st.caption(f'Using {with_bundles.labels[shown.model]} bundles. No personalized bundle is available.')
        first = shown.bundles[0]
        if 'release_year' in games:
            st.caption('2026 catalog snapshot · Simulated discount')
        st.html(ui.bundle_hero(ui.bundle_games(first, games), summarize(first, games), images))
        st.page_link(BUNDLES_PAGE, label='View bundle recommendations', icon=':material/arrow_forward:')

choices = model_choices(models)
if choices is not None:
    top = list_to_show(recs, player_id, choices.default, choices.default)
    if not top.rows.empty:
        st.markdown('#### Recommended for this player')
        st.html(ui.shelf(ui.recommended_games(top.rows.head(SHELF_SIZE), games), images))
        st.page_link(RECS_PAGE, label='View all recommended games', icon=':material/arrow_forward:')
    gems = gem_picks(recs, player_id, skip=top.rows['item_id'].head(SHELF_SIZE))
    if not gems.empty:
        st.markdown('#### Discovery picks')
        st.html(ui.shelf(ui.recommended_games(gems, games), images))
