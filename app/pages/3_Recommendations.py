"""Recommendations: the chosen player's top-20 list from a model, with a reason for each game.

Shows the player chosen on the Player lookup page (``app.data.PLAYER_KEY``).
The model picker comes from the ``models`` table; when the chosen model has no
list for the player (the ALS models need a liked training game), the default
model's list is shown instead.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.data import chosen_player, load_or_stop  # noqa: E402
from app.players import find_player  # noqa: E402
from app.recommendations import (TOP_N, fallback_message, gem_count, genre_note, list_table,  # noqa: E402
                                 list_to_show, model_choices, tier_note)

MODEL_KEY = 'recs_model'

st.set_page_config(page_title='Recommendations', layout='wide')
st.title('Recommendations')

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

choices = model_choices(load_or_stop('models'))
if choices is None:
    st.warning('The export has no models (table `models` is empty), so there is nothing to show.')
    st.stop()

st.subheader(f'Player `{player_id}`')
st.caption(f'Tier: {row["user_tier"]}')
note = tier_note(row['user_tier'])
if note:
    st.caption(note)

if st.session_state.get(MODEL_KEY) not in choices.names:
    st.session_state.pop(MODEL_KEY, None)  # a model from another export: start from the default again
chosen = st.selectbox('Model', choices.names, index=choices.index_of_default(), key=MODEL_KEY,
                      format_func=lambda m: choices.labels[m],
                      help=f'The default, {choices.labels[choices.default]}, is the final model.')

shown = list_to_show(load_or_stop('recommendations'), player_id, chosen, choices.default)
if shown.fell_back:
    st.info(fallback_message(choices, chosen))
if shown.rows.empty:
    st.warning(f'No recommendations for this player from {choices.labels[chosen]}.')
    st.stop()

gems = gem_count(shown.rows)
st.markdown(f'#### Top {len(shown.rows)} from {choices.labels[shown.model]}')
no_profile = genre_note(shown.model, load_or_stop('player_genres'), player_id)
if no_profile:
    st.caption(no_profile)
if gems:
    st.caption(f'{gems} of {len(shown.rows)} are hidden gems: good games outside the most-played ones, '
               'picked for this player.')
if len(shown.rows) < TOP_N:
    st.caption(f'This list has {len(shown.rows)} games, fewer than the usual {TOP_N}.')

table = list_table(shown.rows, load_or_stop('games'))
st.dataframe(table, hide_index=True, width='stretch',
             column_config={
                 'Rank': st.column_config.NumberColumn(width='small'),
                 'Hidden gem': st.column_config.CheckboxColumn(
                     '💎 Gem', width='small',
                     help='Hidden gem: a lesser-known game (outside the popular band) that suits this player.'),
                 'Price': st.column_config.NumberColumn(
                     format='$%.2f', width='small', help='2017-18 store list price (USD); empty when unknown.'),
                 'Why': st.column_config.TextColumn(width='large'),
             })
st.caption('Owned games are never recommended. Popularity means play counts among the players in our data '
           '(2016), not Steam overall.')
