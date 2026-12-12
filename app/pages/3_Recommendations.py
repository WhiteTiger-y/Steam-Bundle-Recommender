"""Recommended Games: the chosen player's top-20 list from a model as store rows, with a reason for each game.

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

from app import ui  # noqa: E402
from app.components import player_or_stop, show_images  # noqa: E402
from app.data import using_2026, load_or_stop  # noqa: E402
from app.recommendations import (TOP_N, fallback_message, gem_count, genre_note, list_to_show,  # noqa: E402
                                 model_choices, tier_note)

MODEL_KEY = 'recs_model'

st.title('Recommended Games')
row = player_or_stop()
player_id = row['user_id']

choices = model_choices(load_or_stop('models'))
if choices is None:
    st.warning('The export has no models (table `models` is empty), so there is nothing to show.')
    st.stop()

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
    st.caption(f'{gems} of {len(shown.rows)} are discovery picks outside the most-played group.')
if len(shown.rows) < TOP_N:
    st.caption(f'This list has {len(shown.rows)} games, fewer than the usual {TOP_N}.')

st.html(ui.game_rows(ui.recommended_games(shown.rows, load_or_stop('games')), show_images()))
if using_2026():
    st.caption('2026 library sample · December catalog prices may include sales. '
               'Bundle discounts are simulated using historical data.')
else:
    st.caption('Owned games are never recommended. Prices are 2017-18 store list prices (USD). Popularity means play counts among the players in our data '
           '(2016), not Steam overall.')
