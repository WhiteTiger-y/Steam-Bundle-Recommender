"""Bundles: the chosen player's ranked bundles of 3-5 games, with the price, the budget and a reason per game.

Shows the player chosen on the Player lookup page (``app.data.PLAYER_KEY``).
The model picker lists only models that have bundles and appears when there
is more than one; it preselects the default model when that has bundles.
When the chosen model has none for the player, another model's bundles are
shown instead.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.bundles import (bundle_choices, bundle_heading, bundle_table, bundles_to_show, budget_text,  # noqa: E402
                         fallback_message, markdown_safe, money, summarize)
from app.data import chosen_player, load_or_stop  # noqa: E402
from app.players import find_player  # noqa: E402

MODEL_KEY = 'bundles_model'
RECS_PAGE = 'pages/3_Recommendations.py'

st.set_page_config(page_title='Bundles', layout='wide')
st.title('Bundles')

player_id = chosen_player()
profile = load_or_stop('player_profile')
row = find_player(profile, player_id)
if row is None:
    if player_id:
        st.warning(f'Player `{player_id}` is not in the data.')
    else:
        st.info('No player chosen yet.')
    st.page_link('pages/1_Player_lookup.py', label='Pick a player', icon=':material/person_search:')
    st.stop()

st.subheader(f'Player `{player_id}`')
st.caption(f'Tier: {row["user_tier"]}')

bundles = load_or_stop('bundles')
choices = bundle_choices(load_or_stop('models'), bundles)
if choices is None:
    st.info('Bundles not produced yet: this export has no bundles (table `bundles` is empty).')
    st.page_link(RECS_PAGE, label='See recommendations for this player', icon=':material/arrow_forward:')
    st.stop()

if len(choices.names) > 1:
    if st.session_state.get(MODEL_KEY) not in choices.names:
        st.session_state.pop(MODEL_KEY, None)  # a model from another export: start from the default again
    chosen = st.selectbox('Model', choices.names, index=choices.index_of_default(), key=MODEL_KEY,
                          format_func=lambda m: choices.labels[m],
                          help='Only models that have bundles are listed.')
else:
    chosen = choices.default

shown = bundles_to_show(bundles, player_id, chosen, choices)
if shown.fell_back:
    st.info(fallback_message(choices, chosen, shown.model))
if shown.rows.empty:
    st.warning('No bundles for this player.')
    st.page_link(RECS_PAGE, label='See their recommendations instead', icon=':material/arrow_forward:')
    st.stop()

count = len(shown.rows)
st.markdown(f'#### {count} bundle{"s" if count != 1 else ""} from {choices.labels[shown.model]}')
st.caption('Each bundle has 3-5 games the player does not own, priced together; the best bundle comes first.')

games = load_or_stop('games')
for _, bundle in shown.rows.iterrows():
    summary = summarize(bundle, games)
    with st.container(border=True):
        st.markdown(f'##### {bundle_heading(int(bundle["bundle_rank"]), summary)}')
        total, price, saving = st.columns(3)
        total.metric('List total', money(summary.list_total))
        price.metric('Bundle price', money(summary.bundle_price))
        saving.metric('You save', f'{money(summary.saving)} ({summary.saving_share:.0%})')
        st.markdown(markdown_safe(budget_text(summary)))
        st.dataframe(bundle_table(bundle, games), hide_index=True, width='stretch',
                     column_config={
                         'Hidden gem': st.column_config.CheckboxColumn(
                             '💎 Gem', width='small',
                             help='Hidden gem: a lesser-known game (outside the popular band).'),
                         'Price': st.column_config.NumberColumn(
                             format='$%.2f', width='small',
                             help='2017-18 store list price (USD); $0.00 when free.'),
                         'Why': st.column_config.TextColumn(width='large'),
                     })

st.caption('Prices are 2017-18 store list prices in USD, not what players paid. Popularity means play counts '
           'among the players in our data (2016), not Steam overall.')
