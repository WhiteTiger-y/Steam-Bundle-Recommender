"""Bundle Recommendations: the chosen player's ranked bundles of 3-5 games as store cards, with the price, the
budget and a reason per game.

The model picker lists only models that have bundles and appears when there
is more than one; it preselects the ALS + gem boost model, which Track A
builds the bundles from. When the chosen model has none for the player,
popularity bundles are shown instead.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from app.bundles import (DISCOUNT_NOTE, bundle_choices, bundles_to_show, fallback_message, summarize)  # noqa: E402
from app.components import RECS_PAGE, player_or_stop, show_images  # noqa: E402
from app.data import using_2026, load_or_stop  # noqa: E402

MODEL_KEY = 'bundles_model'

st.title('Bundle Recommendations')
player_id = player_or_stop()['user_id']

bundles = load_or_stop('bundles')
choices = bundle_choices(load_or_stop('models'), bundles)
if choices is None:
    st.info('Bundles not produced yet: this export has no bundles (table `bundles` is empty).')
    st.page_link(RECS_PAGE, label='See recommendations for this player', icon=':material/arrow_forward:')
    st.stop()

model_col, price_col = st.columns(2)
if len(choices.names) > 1:
    if st.session_state.get(MODEL_KEY) not in choices.names:
        st.session_state.pop(MODEL_KEY, None)  # a model from another export: start from the default again
    chosen = model_col.selectbox('Model', choices.names, index=choices.index_of_default(), key=MODEL_KEY,
                          format_func=lambda m: choices.labels[m],
                          help='Only models that have bundles are listed.')
else:
    chosen = choices.default

shown = bundles_to_show(bundles, player_id, chosen, choices)
if shown.fell_back:
    recs = load_or_stop('recommendations')
    has_list = bool(((recs['user_id'] == player_id) & (recs['model'] == chosen)).any())
    st.info(fallback_message(choices, chosen, shown.model, has_list))
if shown.rows.empty:
    st.warning('No bundles for this player.')
    st.page_link(RECS_PAGE, label='See their recommendations instead', icon=':material/arrow_forward:')
    st.stop()

bundle_list = shown.bundles
ceiling = max(1, math.ceil(shown.rows['bundle_price'].max()))
limit = price_col.slider('Maximum bundle price', 0, ceiling, ceiling, format='$%d',
                         key=f'limit_{player_id}_{shown.model}',
                         help='Filters existing bundles. The estimated budget stays the same.')
matches = [b for b in bundle_list if b['bundle_price'].iat[0] <= limit]
count = len(matches)
st.markdown(f'**{count} bundle{"s" if count != 1 else ""} from {choices.labels[shown.model]}**'
            f' · {len(bundle_list)} available before filtering')
if not matches:
    minimum = shown.rows['bundle_price'].min()
    st.info(f'No bundle fits this limit. Raise it to at least ${math.ceil(minimum)} to see the lowest-priced option.')
    st.stop()

games = load_or_stop('games')
images = show_images()
for bundle in matches:
    st.html(ui.bundle_card(int(bundle['bundle_rank'].iat[0]), ui.bundle_games(bundle, games),
                           summarize(bundle, games), images))

st.caption('Each bundle starts with a popular anchor. Discovery picks fall outside the most-played group. '
           'All games are new to this library.')
if using_2026():
    st.caption('2026 library sample · December catalog prices may include sales. '
               'Bundle discounts are simulated using historical data.')
else:
    st.caption(f'The discount is {DISCOUNT_NOTE}. Prices are 2017-18 store list prices in USD, not what players paid. '
           'Popularity means play counts among the players in our data (2016), not Steam overall.')
