"""Backlog profile: what a player owns but has not played, and their genre taste.

Shows the player chosen on the Player lookup page (``app.data.PLAYER_KEY``).
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.backlog import backlog_summary, genre_scores, genre_scores_long, player_library, unplayed_table  # noqa: E402
from app.contract import GENRE_SCORE_RANGE  # noqa: E402
from app.data import chosen_player, load_or_stop  # noqa: E402
from app.players import find_player  # noqa: E402

BAR_COLOR = '#257de0'
SCORE_HELP = {
    'Exposure': 'Plays this genre more (+) or less (−) than the average player.',
    'Satisfaction': "Likes this genre's games more (+) or less (−) than the genre's average player.",
}

st.set_page_config(page_title='Backlog profile', layout='wide')
st.title('Backlog profile')


def genre_chart(long: pd.DataFrame, score_type: str, order: list) -> alt.LayerChart:
    """Horizontal bars for one score type on the fixed score range, with a zero line and tooltips."""
    data = long[long['score_type'] == score_type]
    low, high = GENRE_SCORE_RANGE
    ticks = [t / 2 for t in range(math.ceil(low * 2), math.floor(high * 2) + 1)]  # every 0.5, 0 included
    x = alt.X('score:Q', title=None, scale=alt.Scale(domain=[low, high], clamp=True),
              axis=alt.Axis(values=ticks, format='.1~f',
                            labelExpr="datum.value > 0 ? '+' + datum.label : datum.label"))
    bars = alt.Chart(data).mark_bar(color=BAR_COLOR, size=14).encode(
        x=x,
        y=alt.Y('genre:N', sort=order, title=None),
        tooltip=[alt.Tooltip('genre:N', title='Genre'),
                 alt.Tooltip('played_games:Q', title='Played games'),
                 alt.Tooltip('score:Q', title=score_type, format='+.2f')],
    )
    zero = alt.Chart(pd.DataFrame({'score': [0.0]})).mark_rule(color='gray', strokeWidth=1).encode(x=x)
    return (bars + zero).properties(title=score_type, height=max(120, 26 * len(order)))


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
if row['user_tier'] == 'no_games':
    st.info('This player owns no games, so there is no backlog or genre taste to show.')
    st.stop()

# --- backlog ---------------------------------------------------------------------
games = player_library(load_or_stop('player_library'), load_or_stop('games'), player_id)
st.markdown('#### Backlog')
if games.empty:
    st.warning(f'The player owns {int(row["library_owned_games"])} games, '
               'but their library is not in the exported data.')
else:
    s = backlog_summary(games)
    cols = st.columns(5)
    cols[0].metric('Owned games', s['owned_games'])
    cols[1].metric('Played', s['played_games'])
    cols[2].metric('Unplayed', s['unplayed_games'])
    cols[3].metric('Backlog share', '–' if s['backlog_share'] is None else f'{s["backlog_share"]:.0%}',
                   help='Unplayed games as a share of owned games.')
    cols[4].metric('Backlog value', f'${s["backlog_value"]:,.2f}',
                   help='Sum of the list prices of the unplayed games (2017-18 USD).')
    cols[4].caption('Prices are 2017-18 store list prices, not what players paid.')
    notes = []
    if s['unknown_games']:
        notes.append(f'{s["unknown_games"]} owned games have unknown playtime and count as neither played nor unplayed.')
    if s['unpriced_unplayed']:
        notes.append(f'{s["unpriced_unplayed"]} unplayed games have no known price and are left out of the value.')
    for note in notes:
        st.caption(note)

    st.markdown('#### Unplayed games')
    table = unplayed_table(games)
    if table.empty:
        st.info('No unplayed games: this player has played everything they own.')
    else:
        st.dataframe(table, hide_index=True, width='stretch',
                     column_config={'Price': st.column_config.NumberColumn(
                         format='$%.2f', help='2017-18 store list price (USD); empty when unknown.')})

# --- genre taste -------------------------------------------------------------------
st.markdown('#### Genre taste')
scores = genre_scores(load_or_stop('player_genres'), player_id)
if scores.empty:
    if row['user_tier'] == 'unplayed_library':
        st.info('This player has not played any games yet, so there is no genre taste to show.')
    else:
        st.info('No genre scores for this player.')
    st.stop()

st.caption(f'Most-played genres first. Scores run from {GENRE_SCORE_RANGE[0]:g} to {GENRE_SCORE_RANGE[1]:g}; '
           '0 is average.')
long = genre_scores_long(scores)
order = scores['genre'].tolist()
left, right = st.columns(2)
for col, score_type in [(left, 'Exposure'), (right, 'Satisfaction')]:
    col.altair_chart(genre_chart(long, score_type, order), width='stretch')
    col.caption(SCORE_HELP[score_type])
missing = int(scores['satisfaction_score'].isna().sum())
if missing:
    right.caption(f'Satisfaction is unknown for {missing} genre{"s" if missing > 1 else ""} (no bar).')

with st.expander('Genre scores as a table'):
    st.dataframe(scores.rename(columns={'genre': 'Genre', 'played_games': 'Played games',
                                        'exposure_score': 'Exposure', 'satisfaction_score': 'Satisfaction'}),
                 hide_index=True, width='stretch',
                 column_config={c: st.column_config.NumberColumn(format='%+.2f') for c in ['Exposure', 'Satisfaction']})
