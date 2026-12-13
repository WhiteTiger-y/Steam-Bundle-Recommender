"""Library: pick an anonymized player and see the games they own, their backlog and their genre taste.

The chosen player is kept in session state (``app.data.PLAYER_KEY``) so the
other pages show the same player.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.backlog import (STATUS_FILTERS, backlog_summary, backlog_value_text, genre_scores,  # noqa: E402
                         genre_scores_long, library_table, player_library)
from app.charts import genre_bars  # noqa: E402
from app.components import BUNDLES_PAGE, RECS_PAGE, show_images  # noqa: E402
from app.contract import GENRE_SCORE_RANGE, USER_TIERS  # noqa: E402
from app.data import choose_player, chosen_player, load_optional, load_or_stop, player_label, run_settings_or_stop  # noqa: E402
from app.insights import group_name  # noqa: E402
from app.live_panel import steam_account_panel  # noqa: E402
from app.players import filter_players, find_player, player_summary, random_player, tier_counts  # noqa: E402
from app.ui import image_url  # noqa: E402

MAX_OPTIONS = 1000  # the select box lists at most this many matching players

SCORE_HELP = {
    'Exposure': 'Plays this genre more (+) or less (−) than the average player.',
    'Satisfaction': "Likes this genre's games more (+) or less (−) than the genre's average player.",
}

st.title('Library')
st.caption('Players are shown by anonymized ID only.')

run = run_settings_or_stop()
steam_account_panel(run)
profile = load_or_stop('player_profile')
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

labels = {i: player_label(i) for i in shown}

pick_col, random_col = st.columns([4, 1], vertical_alignment='bottom')
picked = pick_col.selectbox(
    f'Player ({len(ids)} of {len(profile)} match)', shown,
    index=shown.index(current) if current in shown else None,
    format_func=labels.get, placeholder='Type or pick a player ID')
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

st.caption(f'Tier: {summary["tier"]}. {summary["tier_description"]} '
           + (f'Evaluation group: {summary["eval_group"]} training games.' if summary['eval_group']
              else 'Not in the evaluation split.'))
bundles_col, recs_col, _ = st.columns([1, 1, 2])
bundles_col.page_link(BUNDLES_PAGE, label='See their bundles', icon=':material/arrow_forward:')
recs_col.page_link(RECS_PAGE, label='See recommended games', icon=':material/arrow_forward:')
if summary['note']:
    st.info(summary['note'])
group = group_name(load_optional('player_segments'), load_optional('segments'), current)
if group:
    st.caption(f'Player group: **{group}**. See Insights for all groups.')
if not summary['owned_games']:
    st.stop()

# --- owned games (left) and stats (right) ----------------------------------------------
games = player_library(load_or_stop('player_library'), load_or_stop('games'), current)
list_col, side = st.columns([2, 1], gap='large')
if games.empty:
    list_col.warning(f'The player owns {summary["owned_games"]} games, but their library is not in the exported data.')
else:
    s = backlog_summary(games)
    # Fixed labels: with per-player counts in them the browser loses the selection when the player changes.
    status = list_col.radio('Show', STATUS_FILTERS, horizontal=True, key='library_status')
    images = show_images()
    table = library_table(games, status)
    if table.empty:
        list_col.info('No unplayed games: this player has played everything they own.' if status == 'Unplayed'
                      else 'No played games.')
    else:
        if images:
            table.insert(0, 'Image', [image_url(i) for i in table['item_id']])
        list_col.dataframe(table.drop(columns='item_id'), hide_index=True, width='stretch', row_height=46,
                           height=min(640, 40 + 46 * len(table)), placeholder='–',
                           column_config={
                               'Image': st.column_config.ImageColumn('', width='small'),
                               'Hours': st.column_config.NumberColumn(format='%.1f', help='Empty when unknown.'),
                               'Price': st.column_config.NumberColumn(
                                   format='$%.2f', help='Catalog price; empty when unknown.')})

    a, b = side.columns(2)
    a.metric('Owned games', f'{s["owned_games"]:,}')
    b.metric('Played', f'{s["played_games"]:,}')
    a.metric('Unplayed', f'{s["unplayed_games"]:,}')
    b.metric('Backlog share', '–' if s['backlog_share'] is None else f'{s["backlog_share"]:.0%}',
             help='Unplayed games as a share of owned games.')
    value, value_note = backlog_value_text(s)
    side.metric('Backlog value', value,
                help='Sum of the catalog prices of unplayed games, not what the player paid.')
    if value_note:
        side.caption(value_note)
    if s['unknown_games']:
        side.caption(f'{s["unknown_games"]} owned games have unknown playtime and count as neither played nor unplayed.')

# --- genre taste ---------------------------------------------------------------------------
st.markdown('#### Genre taste')
scores = genre_scores(load_or_stop('player_genres'), current)
if scores.empty:
    st.info('This player has not played any games yet, so there is no genre taste to show.'
            if summary['tier'] == 'unplayed_library' else 'No genre scores for this player.')
    st.stop()

st.caption(f'Most-played genres first. Scores run from {GENRE_SCORE_RANGE[0]:g} to {GENRE_SCORE_RANGE[1]:g}; '
           '0 is average.')
long = genre_scores_long(scores)
order = scores['genre'].tolist()
for col, score_type in zip(st.columns(2), ['Exposure', 'Satisfaction']):
    col.altair_chart(genre_bars(long, score_type, order), width='stretch')
    col.caption(SCORE_HELP[score_type])
missing = int(scores['satisfaction_score'].isna().sum())
if missing:
    col.caption(f'Satisfaction is unknown for {missing} genre{"s" if missing > 1 else ""} (no bar).')

with st.expander('Genre scores as a table'):
    st.dataframe(scores.rename(columns={'genre': 'Genre', 'played_games': 'Played games',
                                        'exposure_score': 'Exposure', 'satisfaction_score': 'Satisfaction'}),
                 hide_index=True, width='stretch',
                 column_config={c: st.column_config.NumberColumn(format='%+.2f') for c in ['Exposure', 'Satisfaction']})
