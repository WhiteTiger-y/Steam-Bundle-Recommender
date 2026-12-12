"""Bundle Recommendations: the chosen player's ranked bundles of 3-5 games as store cards, with the price, the
budget and a reason per game.

The model picker lists only models that have bundles and appears when there
is more than one. Live 2026 defaults to Blend and historical exports prefer ALS + gem boost. When the chosen model has none for the player,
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
from app.data import live_account, using_2026, load_or_stop  # noqa: E402

st.title('Bundle Recommendations')
player_id = player_or_stop()['user_id']

if using_2026():
    from app.live_panel import preference_panel
    preference_panel()

MODEL_KEY = 'bundles_model_2026_blend' if using_2026() else 'bundles_model'

bundles = load_or_stop('bundles')
choices = bundle_choices(load_or_stop('models'), bundles)
if choices is None:
    if using_2026():
        st.info('No complete bundles available. Try a wider budget or fewer exclusions in the sidebar.')
        st.stop()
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
if using_2026():
    if shown.model == 'blend_2026':
        account = live_account()
        st.caption(f'Blend ranking · {account.blend_weight:.1%} ALS + discovery · '
                   f'{1 - account.blend_weight:.1%} popularity · Based on {account.learned:,} recognized played games')
    matches = bundle_list
    price_col.markdown('**Price tiers · after discount**')
    price_col.caption('Cheap < $15 · Medium $15–$34.99 · High $35+')
    st.markdown(f'**{len(matches)} bundles from {choices.labels[shown.model]}** · Customize in the sidebar')
else:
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


def render(bundle, tier=None):
    st.html(ui.bundle_card(int(bundle['bundle_rank'].iat[0]), ui.bundle_games(bundle, games),
                           summarize(bundle, games), images, tier))


if using_2026():
    from app.live_bundles import STYLES, price_tier
    styles = getattr(live_account(), 'styles', {})
else:
    styles = {}

if styles:
    groups = {style: [b for b in matches if styles[shown.model, int(b.bundle_rank.iat[0])] == style]
              for style in STYLES}
    popular = choices.labels[shown.model] == 'Popular'
    labels = ['Popular Picks' if popular else 'Best Match', 'Explore', 'Budget']
    descriptions = [
        'Highly ranked by player count.' if popular else 'Prioritizes games that match your play history.',
        'Favors lesser-known games and, when possible, genres outside your most-played genre.',
        'Favors lower-priced games to fit more titles into each price tier.',
    ]
    prefs = live_account().preferences
    if prefs.minimum is not None or prefs.maximum is not None:
        upper = f'${prefs.maximum:,.2f}' if prefs.maximum is not None else 'no maximum'
        st.caption(f'Your budget per bundle · ${prefs.minimum or 0:.2f} to {upper}')
    if any(len(group) < prefs.count for group in groups.values()):
        st.caption('Some categories have fewer matches. Try widening your budget or removing exclusions.')
    tabs = st.tabs([f'{name} ({len(group)})' for name, group in zip(labels, groups.values())])
    for tab, group, description in zip(tabs, groups.values(), descriptions):
        with tab:
            st.caption(description)
            if not group:
                st.info('No bundles in this category match the current filters.')
            for bundle in sorted(group, key=lambda b: b.bundle_price.iat[0]):
                render(bundle, price_tier(bundle.bundle_price.iat[0]))
else:
    for bundle in matches:
        render(bundle)

st.caption('Each bundle starts with a popular anchor. Discovery picks fall outside the most-played group. '
           'All games are new to this library.')
if using_2026():
    st.caption('2026 library sample · December catalog prices may include sales. '
               'Bundle discounts are simulated using historical data.')
else:
    st.caption(f'The discount is {DISCOUNT_NOTE}. Prices are 2017-18 store list prices in USD, not what players paid. '
           'Popularity means play counts among the players in our data (2016), not Steam overall.')
