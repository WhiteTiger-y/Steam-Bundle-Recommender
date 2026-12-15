"""Streamlit pieces shared by the pages: the player bar and whether to load game images."""
from html import escape

import pandas as pd
import streamlit as st

from app.backlog import genre_scores
from app.data import using_2026, choose_player, chosen_player, load_or_stop, player_label, run_settings_or_stop
from app.players import find_player, random_player

INSIGHTS_PAGE = 'pages/7_Insights.py'
FEATURED_PAGE = 'pages/0_Featured.py'
LIBRARY_PAGE = 'pages/1_Library.py'
RECS_PAGE = 'pages/3_Recommendations.py'
COMPARISON_PAGE = 'pages/4_Model_comparison.py'
BUNDLES_PAGE = 'pages/5_Bundles.py'
ABOUT_PAGE = 'pages/6_About.py'


def show_images() -> bool:
    """Game images need real Steam app IDs; the mock games' IDs are made up."""
    return run_settings_or_stop().mode != 'mock'


def player_bar() -> pd.Series | None:
    """Who the page is for, with buttons to change that. Returns the player's profile row, or None after
    saying that no (known) player is chosen."""
    profile = load_or_stop('player_profile')
    player_id = chosen_player()
    row = find_player(profile, player_id)
    text, random_col, pick_col = st.columns([5, 1.3, 1.3], vertical_alignment='center')
    if row is not None:
        genres = genre_scores(load_or_stop('player_genres'), player_id)
        top = ', '.join(genres.loc[genres['played_games'] > 0, 'genre'].head(3))
        taste = f'Top genres · {escape(top)}' if top else 'No genre history available'
        history = ''
        if row['library_played_games']:
            library = load_or_stop('player_library')
            played = library[(library['user_id'] == player_id) & (library['playtime_min'] > 0)]
            names = load_or_stop('games').set_index('item_id')['name']
            titles = played.nlargest(2, 'playtime_min')['item_id'].map(names).dropna()
            if not titles.empty:
                history = '<br>Top games · ' + escape(' · '.join(titles))
        tier = row['user_tier'].replace('_', ' ')
        if using_2026():
            tier = '2026 live · ' + tier
        text.html(f'<div class="sb-player">Player <b>{escape(player_label(player_id))}</b> · {escape(tier)} · '
                  f'{int(row["library_owned_games"]):,} owned · '
                  f'{int(row["library_played_games"]):,} played · {int(row["library_unplayed_games"]):,} unplayed'
                  f'<br>{taste}{history}</div>')
    elif player_id:
        text.warning(f'Player `{player_id}` is not in the data.')
    else:
        text.info('No player chosen yet. Try a random player, or choose one.')
    random_col.button('Random player', width='stretch',
                      on_click=lambda: choose_player(random_player(profile['user_id'], chosen_player())))
    pick_col.page_link(LIBRARY_PAGE, label='Choose player', icon=':material/person_search:')
    return row


def player_or_stop() -> pd.Series:
    """``player_bar``, but the page ends there without a player."""
    row = player_bar()
    if row is None:
        st.stop()
    return row
