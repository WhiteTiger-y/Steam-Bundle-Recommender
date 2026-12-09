"""Player lookup: pick an anonymized player and see their tier and library summary.

The chosen player is kept in session state (``app.data.PLAYER_KEY``) so the
other pages show the same player.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.contract import USER_TIERS  # noqa: E402
from app.data import choose_player, chosen_player, load_or_stop, run_settings_or_stop  # noqa: E402
from app.players import filter_players, find_player, player_summary, random_player, tier_counts  # noqa: E402

MAX_OPTIONS = 1000  # the select box lists at most this many matching players

st.set_page_config(page_title='Player lookup', layout='wide')
st.title('Player lookup')
st.caption('Players are shown by anonymized ID only.')

profile = load_or_stop('player_profile')
run = run_settings_or_stop()
counts = tier_counts(profile)
if run.demo_players_per_tier is not None:
    st.caption(f'This export holds a demo sample of up to {run.demo_players_per_tier} players per tier, '
               'so tier counts describe the sample, not every player.')

left, right = st.columns([2, 1])
tiers = left.multiselect('Tier', USER_TIERS, key='lookup_tiers', placeholder='All tiers',
                         format_func=lambda t: f'{t} ({counts[t]})')
query = right.text_input('ID contains', key='lookup_query', placeholder='e.g. u3f9a')

matches = filter_players(profile, tiers, query)
ids = matches['user_id'].tolist()
shown = ids[:MAX_OPTIONS]
current = chosen_player()

pick_col, random_col = st.columns([4, 1], vertical_alignment='bottom')
picked = pick_col.selectbox(
    f'Player ({len(ids)} of {len(profile)} match)', shown,
    index=shown.index(current) if current in shown else None,
    placeholder='Type or pick a player ID')
random_col.button('Random player', on_click=lambda: choose_player(random_player(ids, chosen_player())),
                  disabled=not ids, width='stretch')
if len(ids) > MAX_OPTIONS:
    st.caption(f'Showing the first {MAX_OPTIONS} matches; narrow the search to see the rest.')

if picked is not None and picked != current:
    choose_player(picked)
    current = picked

row = find_player(profile, current)
if row is None:
    if current:
        st.warning(f'Player `{current}` is not in the data; pick another one.')
    else:
        st.info('Pick a player above, or press **Random player**.')
    st.stop()

summary = player_summary(row, run.tier_edges)
st.subheader(f'Player `{summary["user_id"]}`')
if current not in ids:
    st.caption('This player does not match the current filter.')

cols = st.columns(6)
cols[0].metric('Tier', summary['tier'])
cols[1].metric('Owned games', summary['owned_games'])
cols[2].metric('Played', summary['played_games'])
cols[3].metric('Unplayed', summary['unplayed_games'])
share = summary['backlog_share']
cols[4].metric('Backlog share', '–' if share is None else f'{share:.0%}',
               help='Unplayed games as a share of owned games.')
cols[5].metric('Evaluation group', summary['eval_group'] or '–',
               help='Training games in the evaluation split: ' + ', '.join(run.eval_groups) + '.')

st.caption(summary['tier_description'])
if summary['eval_group'] is None:
    st.caption('Not in the evaluation split.')
if summary['unknown_games']:
    st.caption(f'{summary["unknown_games"]} owned games have unknown playtime '
               'and count as neither played nor unplayed.')
if summary['note']:
    st.info(summary['note'])
if summary['owned_games']:
    st.page_link('pages/2_Backlog_profile.py', label='See this player\'s backlog profile', icon=':material/arrow_forward:')
st.page_link('pages/3_Recommendations.py', label='See recommendations for this player', icon=':material/arrow_forward:')
st.page_link('pages/5_Bundles.py', label='See bundles for this player', icon=':material/arrow_forward:')
