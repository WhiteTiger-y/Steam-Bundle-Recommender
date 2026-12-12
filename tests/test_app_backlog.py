"""Backlog profile logic (app/backlog.py) on the mock data, and the Library page in Streamlit's AppTest."""
import json
import math

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app import contract, settings
from app.backlog import (LIBRARY_COLUMNS, backlog_summary, backlog_value_text, display_name, genre_scores, genre_scores_long,
                         library_table, player_library)
from app.data import PLAYER_KEY
from app.make_mock_data import write_mock_data

HOME = str(settings.ROOT / 'app' / 'Home.py')
LIBRARY_PAGE = 'pages/1_Library.py'  # relative to Home.py


@pytest.fixture(scope='module')
def tables():
    return {name: contract.read_table(settings.MOCK_DATA_DIR, name) for name in contract.TABLES}


def player_of_tier(tables, tier):
    profile = tables['player_profile']
    return profile.loc[profile['user_tier'] == tier, 'user_id'].iloc[0]


def library_of(tables, user_id):
    return player_library(tables['player_library'], tables['games'], user_id)


# --- small helpers ---------------------------------------------------------------

def test_display_name():
    assert display_name('Shadow Tide', '900000') == 'Shadow Tide'
    assert display_name(None, '900040') == 'Unknown game (900040)'


# --- library join ----------------------------------------------------------------

def test_library_matches_the_profile(tables):
    user_id = player_of_tier(tables, 'warm')
    games = library_of(tables, user_id)
    row = tables['player_profile'].set_index('user_id').loc[user_id]
    assert list(games.columns) == LIBRARY_COLUMNS
    s = backlog_summary(games)
    assert (s['owned_games'], s['played_games'], s['unplayed_games']) == (
        row['library_owned_games'], row['library_played_games'], row['library_unplayed_games'])
    assert s['backlog_share'] == pytest.approx(row['backlog_share'])


def test_library_join_brings_names_genres_and_known_prices(tables):
    user_id = player_of_tier(tables, 'medium')
    games = library_of(tables, user_id)
    info = tables['games'].set_index('item_id')
    assert games['name'].notna().all()
    assert games['name'].str.lower().is_monotonic_increasing
    for _, g in games.iterrows():
        assert g['genres'] == list(info.loc[g['item_id'], 'genres_clean'])
        if info.loc[g['item_id'], 'can_price']:
            assert g['list_price'] == info.loc[g['item_id'], 'list_price']
        else:
            assert pd.isna(g['list_price'])


def test_library_of_a_player_without_one_is_empty(tables):
    games = library_of(tables, player_of_tier(tables, 'no_games'))
    assert games.empty and list(games.columns) == LIBRARY_COLUMNS
    s = backlog_summary(games)
    assert s['owned_games'] == 0 and s['backlog_share'] is None and s['backlog_value'] == 0
    assert library_table(games, 'Unplayed').empty


def test_game_missing_from_games_gets_a_placeholder():
    library = pd.DataFrame({'user_id': ['u1', 'u1'], 'item_id': ['1', '2'], 'play_status': ['unplayed', 'played'],
                            'playtime_min': [0.0, 10.0], 'preference_label': ['unknown', 'like']})
    games = pd.DataFrame({'item_id': ['1'], 'name': ['Known'], 'genres_clean': [['RPG']],
                          'list_price': [5.0], 'can_price': [True]})
    joined = player_library(library, games, 'u1')
    assert joined['name'].tolist() == ['Known', 'Unknown game (2)']
    assert joined['genres'].tolist() == [['RPG'], []]
    assert pd.isna(joined.loc[1, 'list_price'])


# --- backlog summary and table ---------------------------------------------------

def make_games(rows):
    return pd.DataFrame(rows, columns=['item_id', 'name', 'genres', 'list_price', 'play_status'])


def test_backlog_summary_counts_and_value():
    games = make_games([
        ('1', 'A', ['RPG'], 10.0, 'unplayed'),
        ('2', 'B', [], None, 'unplayed'),
        ('3', 'C', ['Indie'], 0.0, 'unplayed'),
        ('4', 'D', ['Action'], 20.0, 'played'),
        ('5', 'E', [], 5.0, 'unknown'),
    ])
    s = backlog_summary(games)
    assert (s['owned_games'], s['played_games'], s['unplayed_games'], s['unknown_games']) == (5, 1, 3, 1)
    assert s['backlog_share'] == pytest.approx(3 / 5)
    assert s['backlog_value'] == pytest.approx(10.0)
    assert s['unpriced_unplayed'] == 1


@pytest.mark.parametrize('unplayed, unpriced, total, value, note', [
    (0, 0, 0.0, '–', 'No unplayed games.'),
    (1, 1, 0.0, 'Unknown', 'No price data for the unplayed games.'),
    (2, 0, 0.0, '$0.00', 'The unplayed games with a known price are all free.'),
    (3, 1, 0.0, '$0.00', 'The unplayed games with a known price are all free. '
                         '1 unplayed game has no known price and is left out.'),
    (5, 2, 1234.5, '$1,234.50', '2 unplayed games have no known price and are left out.'),
    (2, 0, 9.99, '$9.99', None),
])
def test_backlog_value_says_why_it_is_zero(unplayed, unpriced, total, value, note):
    summary = {'unplayed_games': unplayed, 'unpriced_unplayed': unpriced, 'backlog_value': total}
    assert backlog_value_text(summary) == (value, note)


def test_library_table_formats_rows():
    games = make_games([
        ('1', 'A', ['RPG', 'Indie'], 10.0, 'unplayed'),
        ('2', 'B', [], None, 'unplayed'),
        ('3', 'C', ['Indie'], 0.0, 'unplayed'),
        ('4', 'D', ['Action'], 20.0, 'played'),
    ]).assign(playtime_min=[0, 0, 0, 90])
    assert library_table(games)['Game'].tolist() == ['A', 'B', 'C', 'D']
    played = library_table(games, 'Played')
    assert played[['item_id', 'Game', 'Status', 'Hours']].values.tolist() == [['4', 'D', 'Played', 1.5]]
    table = library_table(games, 'Unplayed')
    assert table[['Game', 'Genres']].to_dict('list') == {'Game': ['A', 'B', 'C'], 'Genres': ['RPG, Indie', '–', 'Indie']}
    assert table['Price'].dtype == float  # numeric so the table sorts by price; unknown is NaN
    assert table['Price'].tolist()[::2] == [10.0, 0.0] and math.isnan(table['Price'].iloc[1])


def test_library_table_of_the_mock_unplayed_library(tables):
    user_id = player_of_tier(tables, 'unplayed_library')
    games = library_of(tables, user_id)
    owned = tables['player_profile'].set_index('user_id').loc[user_id, 'library_unplayed_games']
    assert len(library_table(games, 'Unplayed')) == owned


# --- genre scores ----------------------------------------------------------------

def test_genre_scores_are_sorted_most_played_first(tables):
    user_id = player_of_tier(tables, 'warm')
    scores = genre_scores(tables['player_genres'], user_id)
    assert len(scores) == (tables['player_genres']['user_id'] == user_id).sum()
    assert scores['played_games'].is_monotonic_decreasing
    low, high = contract.GENRE_SCORE_RANGE
    assert scores['exposure_score'].between(low, high).all()


def test_genre_scores_clip_and_keep_null_satisfaction():
    rows = pd.DataFrame({'user_id': ['u1'] * 3, 'genre': ['A', 'B', 'C'], 'played_games': [1, 3, 3],
                         'exposure_score': [2.0, -3.0, 0.5], 'satisfaction_score': [None, 0.2, 9.0]})
    scores = genre_scores(rows, 'u1')
    assert scores['genre'].tolist() == ['C', 'B', 'A']  # played 3, 3, 1; ties by exposure
    assert scores['exposure_score'].tolist() == [0.5, -1.0, 1.5]
    assert math.isnan(scores.loc[2, 'satisfaction_score']) and scores.loc[0, 'satisfaction_score'] == 1.5
    long = genre_scores_long(scores)
    assert len(long) == 6 and set(long['score_type']) == {'Exposure', 'Satisfaction'}
    sat = long[long['score_type'] == 'Satisfaction']
    assert sat['genre'].tolist() == ['C', 'B', 'A'] and sat['score'].isna().sum() == 1


def test_genre_scores_of_a_player_without_rows_are_empty(tables):
    assert genre_scores(tables['player_genres'], player_of_tier(tables, 'unplayed_library')).empty


# --- the page --------------------------------------------------------------------

def run_page(player=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(HOME, default_timeout=30)
    if player is not None:
        at.session_state[PLAYER_KEY] = player
    return at.switch_page(LIBRARY_PAGE).run()


def texts(elements):
    return ' '.join(e.value for e in elements)


def test_page_without_a_player_asks_for_one():
    at = run_page()
    assert not at.exception
    assert 'Pick a player' in texts(at.info)


def test_page_for_a_warm_player(tables):
    user_id = player_of_tier(tables, 'warm')
    at = run_page(user_id)
    assert not at.exception
    assert {m.label for m in at.metric} == {'Owned games', 'Played', 'Unplayed', 'Backlog share', 'Backlog value'}
    unplayed = tables['player_profile'].set_index('user_id').loc[user_id, 'library_unplayed_games']
    owned = tables['player_profile'].set_index('user_id').loc[user_id, 'library_owned_games']
    assert len(at.dataframe[0].value) == owned
    at.radio[0].set_value('Unplayed').run()
    assert not at.exception
    table = at.dataframe[0].value
    assert len(table) == unplayed and set(table['Status']) == {'Unplayed'}
    assert 'Image' not in table.columns  # mock games have made-up IDs, so no store images
    assert pd.api.types.is_float_dtype(table['Price'])
    assert json.loads(at.dataframe[0].proto.columns)['Price']['type_config'] == {'type': 'number', 'format': '$%.2f'}
    assert len(at.get('vega_lite_chart')) == 2


def test_page_for_no_games(tables):
    at = run_page(player_of_tier(tables, 'no_games'))
    assert not at.exception
    assert 'owns no games' in texts(at.info)
    assert not at.metric


def test_page_for_an_unplayed_library(tables):
    at = run_page(player_of_tier(tables, 'unplayed_library'))
    assert not at.exception
    assert {m.label: m.value for m in at.metric}['Played'] == '0'
    assert 'not played any games' in texts(at.info)
    assert not at.get('vega_lite_chart')


def test_page_for_an_unknown_player():
    at = run_page('u000000000000')
    assert not at.exception
    assert 'not in the data' in texts(at.warning)


@pytest.fixture
def edited_data(tmp_path, monkeypatch, tables):
    """Mock data with one warm player's library dropped and one medium player's satisfaction nulled."""
    write_mock_data(tmp_path)
    no_library = player_of_tier(tables, 'warm')
    null_sat = player_of_tier(tables, 'medium')
    library = tables['player_library']
    pq.write_table(pa.Table.from_pandas(library[library['user_id'] != no_library],
                                        schema=contract.arrow_schema('player_library'), preserve_index=False),
                   tmp_path / 'player_library.parquet')
    genres = tables['player_genres'].copy()
    genres['satisfaction_score'] = genres['satisfaction_score'].astype(object)
    genres.loc[genres['user_id'] == null_sat, 'satisfaction_score'] = None
    pq.write_table(pa.Table.from_pandas(genres, schema=contract.arrow_schema('player_genres'), preserve_index=False),
                   tmp_path / 'player_genres.parquet')
    monkeypatch.setenv(settings.DATA_DIR_ENV, str(tmp_path))
    return {'no_library': no_library, 'null_sat': null_sat}


def test_page_when_the_library_is_not_exported(edited_data):
    at = run_page(edited_data['no_library'])
    assert not at.exception
    assert 'not in the exported data' in texts(at.warning)
    assert len(at.get('vega_lite_chart')) == 2  # genre taste still shows


def test_page_with_unknown_satisfaction(edited_data):
    at = run_page(edited_data['null_sat'])
    assert not at.exception
    assert 'Satisfaction is unknown for 9 genres' in texts(at.caption)
