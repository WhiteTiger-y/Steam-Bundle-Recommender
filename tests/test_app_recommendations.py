"""Recommendations logic (app/recommendations.py) on small frames and the mock data, and the Recommendations
page in Streamlit's AppTest."""
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app import contract, settings
from app.data import PLAYER_KEY
from app.make_mock_data import write_mock_data
from app.recommendations import (GENRE_MODEL, NO_GENRE_PROFILE, TABLE_COLUMNS, TOP_N, fallback_message, gem_count,
                                 genre_note, list_table, list_to_show, model_choices, player_list, tier_note)

HOME = str(settings.ROOT / 'app' / 'Home.py')
RECS_PAGE = 'pages/3_Recommendations.py'  # relative to Home.py


@pytest.fixture(scope='module')
def tables():
    return {name: contract.read_table(settings.MOCK_DATA_DIR, name) for name in contract.TABLES}


@pytest.fixture(scope='module')
def choices(tables):
    return model_choices(tables['models'])


def players_with_lists(tables):
    """user_id -> set of models with a list."""
    return tables['recommendations'].groupby('user_id')['model'].agg(set).to_dict()


def player_of_tier(tables, tier, with_model=None, without_model=None):
    lists = players_with_lists(tables)
    profile = tables['player_profile']
    for user_id in profile.loc[profile['user_tier'] == tier, 'user_id']:
        models = lists.get(user_id, set())
        if (with_model is None or with_model in models) and (without_model is None or without_model not in models):
            return user_id
    raise LookupError(f'no {tier} player with {with_model} and without {without_model} in the mock data')


def als_model(choices):
    return next(m for m in choices.names if m.startswith('als_') and not m.endswith('gem4'))


# --- model picker ----------------------------------------------------------------

def test_model_choices_follow_position_and_default():
    models = pd.DataFrame({'model': ['b', 'a', 'c'], 'label': ['B', 'A', 'C'],
                           'is_default': [False, False, True], 'position': [2, 1, 3]})
    choices = model_choices(models)
    assert choices.names == ['a', 'b', 'c']
    assert choices.labels == {'a': 'A', 'b': 'B', 'c': 'C'}
    assert choices.default == 'c' and choices.index_of_default() == 2


def test_model_choices_without_a_default_or_models():
    models = pd.DataFrame({'model': ['b', 'a'], 'label': ['B', 'A'], 'is_default': [False, False],
                           'position': [2, 1]})
    assert model_choices(models).default == 'a'
    assert model_choices(models.iloc[0:0]) is None


def test_mock_models_preselect_the_blend(choices):
    assert len(choices.names) == 5
    assert choices.labels[choices.default] == 'Blend (final)'


# --- the list and the fallback ---------------------------------------------------

def make_recs(rows):
    return pd.DataFrame(rows, columns=['user_id', 'model', 'rank', 'item_id', 'reason_type', 'reason_text'])


RECS = make_recs([
    ('u1', 'pop', 2, '20', 'popular', 'Popular'),
    ('u1', 'pop', 1, '10', 'popular', 'Popular'),
    ('u1', 'pop', 3, '30', 'popular', 'Popular'),
    ('u1', 'als', 1, '40', 'hidden_gem', 'Gem'),
    ('u2', 'pop', 1, '10', 'popular', 'Popular'),
])


def test_player_list_is_sorted_and_cut():
    assert player_list(RECS, 'u1', 'pop')['item_id'].tolist() == ['10', '20', '30']
    assert player_list(RECS, 'u1', 'pop', top=2)['rank'].tolist() == [1, 2]
    assert player_list(RECS, 'u2', 'als').empty


def test_list_to_show_uses_the_chosen_model_when_it_has_a_list():
    shown = list_to_show(RECS, 'u1', 'als', default='pop')
    assert (shown.model, shown.fell_back) == ('als', False)
    assert shown.rows['item_id'].tolist() == ['40']


def test_list_to_show_falls_back_to_the_default():
    shown = list_to_show(RECS, 'u2', 'als', default='pop')
    assert (shown.model, shown.fell_back) == ('pop', True)
    assert shown.rows['item_id'].tolist() == ['10']


def test_list_to_show_with_no_list_at_all():
    shown = list_to_show(RECS, 'u3', 'als', default='pop')
    assert shown.rows.empty and not shown.fell_back and shown.model == 'als'
    assert list_to_show(RECS, 'u3', 'pop', default='pop').rows.empty


def test_fallback_message_names_both_models(choices):
    text = fallback_message(choices, als_model(choices))
    assert '**ALS**' in text and '**Blend (final)**' in text and 'liked' in text


def test_tier_note_only_for_popularity_only_tiers():
    assert 'owns no games' in tier_note('no_games')
    assert 'popularity only' in tier_note('unplayed_library')
    assert tier_note('cold') is None and tier_note('warm') is None


def test_genre_note_only_for_genre_popularity_without_scores():
    genres = pd.DataFrame({'user_id': ['u1'], 'genre': ['RPG']})
    assert genre_note(GENRE_MODEL, genres, 'u2') == NO_GENRE_PROFILE
    assert genre_note(GENRE_MODEL, genres, 'u1') is None
    assert genre_note('global_popularity', genres, 'u2') is None


def test_mock_models_include_the_genre_model(choices):
    assert GENRE_MODEL in choices.names


# --- the table -------------------------------------------------------------------

def test_list_table_formats_rows():
    rows = make_recs([
        ('u1', 'm', 1, '1', 'hidden_gem', 'A lesser-known game, because you played X'),
        ('u1', 'm', 2, '2', 'popular', 'Popular'),
        ('u1', 'm', 3, '3', 'similar_players', 'Because you played X'),
        ('u1', 'm', 4, '9', 'popular', 'Popular'),
    ])
    games = pd.DataFrame({'item_id': ['1', '2', '3'], 'name': ['Gem', 'Free one', None],
                          'genres_clean': [['RPG', 'Indie'], [], ['Action']],
                          'list_price': [4.99, 0.0, 10.0], 'can_price': [True, True, False]})
    table = list_table(rows, games)
    assert list(table.columns) == TABLE_COLUMNS
    assert table.drop(columns='Price').to_dict('list') == {
        'Rank': [1, 2, 3, 4],
        'Game': ['Gem', 'Free one', 'Unknown game (3)', 'Unknown game (9)'],
        'Hidden gem': [True, False, False, False],
        'Genres': ['RPG, Indie', '–', 'Action', '–'],
        'Why': ['A lesser-known game, because you played X', 'Popular', 'Because you played X', 'Popular'],
    }
    assert gem_count(rows) == 1
    assert table['Price'].dtype == float  # numeric so the table sorts by price; unknown is NaN
    assert table['Price'].tolist()[:2] == [4.99, 0.0] and table['Price'].iloc[2:].isna().all()


def test_list_table_of_a_mock_player(tables, choices):
    user_id = player_of_tier(tables, 'warm', with_model=als_model(choices))
    shown = list_to_show(tables['recommendations'], user_id, als_model(choices), choices.default)
    table = list_table(shown.rows, tables['games'])
    assert len(table) == TOP_N and table['Rank'].tolist() == list(range(1, TOP_N + 1))
    assert not table['Game'].str.startswith('Unknown game').any()
    assert table['Hidden gem'].dtype == bool and table['Hidden gem'].sum() == gem_count(shown.rows)


# --- the page --------------------------------------------------------------------

def run_page(player=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(HOME, default_timeout=30)
    if player is not None:
        at.session_state[PLAYER_KEY] = player
    return at.switch_page(RECS_PAGE).run()


def texts(elements):
    return ' '.join(e.value for e in elements)


def test_page_without_a_player_asks_for_one():
    at = run_page()
    assert not at.exception
    assert 'No player chosen' in texts(at.info)
    assert not at.selectbox


def test_page_for_an_unknown_player():
    at = run_page('u000000000000')
    assert not at.exception
    assert 'not in the data' in texts(at.warning)


def test_page_shows_the_default_model_first(tables, choices):
    user_id = player_of_tier(tables, 'medium', with_model=choices.default)
    at = run_page(user_id)
    assert not at.exception
    picker = at.selectbox[0]
    assert picker.value == choices.default
    assert picker.options == [choices.labels[m] for m in choices.names]
    table = at.dataframe[0].value
    assert list(table.columns) == TABLE_COLUMNS and len(table) == TOP_N
    assert pd.api.types.is_float_dtype(table['Price'])
    price = json.loads(at.dataframe[0].proto.columns)['Price']
    assert price['type_config'] == {'type': 'number', 'format': '$%.2f'}
    assert 'Top 20 from Blend (final)' in texts(at.markdown)
    assert not at.info


def test_page_switches_model(tables, choices):
    als = als_model(choices)
    user_id = player_of_tier(tables, 'warm', with_model=als)
    at = run_page(user_id)
    at.selectbox[0].select_index(choices.names.index(als)).run()
    assert not at.exception
    assert 'Top 20 from ALS' in texts(at.markdown)
    assert not at.info
    expected = list_table(list_to_show(tables['recommendations'], user_id, als, choices.default).rows,
                          tables['games'])
    assert at.dataframe[0].value['Game'].tolist() == expected['Game'].tolist()


def test_page_falls_back_when_the_model_has_no_list(tables, choices):
    als = als_model(choices)
    user_id = player_of_tier(tables, 'cold', without_model=als)
    at = run_page(user_id)
    at.selectbox[0].select_index(choices.names.index(als)).run()
    assert not at.exception
    assert 'has no list for this player' in texts(at.info)
    assert 'Top 20 from Blend (final)' in texts(at.markdown)
    assert len(at.dataframe[0].value) == TOP_N


@pytest.mark.parametrize('tier', ['no_games', 'unplayed_library'])
def test_page_says_popularity_only(tables, tier):
    at = run_page(player_of_tier(tables, tier))
    assert not at.exception
    assert 'popularity only' in texts(at.caption)
    assert len(at.dataframe[0].value) == TOP_N


@pytest.fixture
def no_models(tmp_path, monkeypatch, tables):
    """Mock data with an empty models table (allowed by the contract for older exports)."""
    write_mock_data(tmp_path)
    empty = tables['models'].iloc[0:0]
    pq.write_table(pa.Table.from_pandas(empty, schema=contract.arrow_schema('models'), preserve_index=False),
                   tmp_path / 'models.parquet')
    monkeypatch.setenv(settings.DATA_DIR_ENV, str(tmp_path))


def test_page_without_models(no_models, tables):
    at = run_page(player_of_tier(tables, 'warm'))
    assert not at.exception
    assert 'no models' in texts(at.warning)
    assert not at.dataframe


def select_model(at, choices, model):
    return at.selectbox[0].select_index(choices.names.index(model)).run()


def test_page_genre_list_without_a_genre_profile(tables, choices):
    at = select_model(run_page(player_of_tier(tables, 'unplayed_library')), choices, GENRE_MODEL)
    assert not at.exception
    assert NO_GENRE_PROFILE in texts(at.caption)


def test_page_genre_list_with_a_genre_profile(tables, choices):
    at = select_model(run_page(player_of_tier(tables, 'warm')), choices, GENRE_MODEL)
    assert not at.exception
    assert NO_GENRE_PROFILE not in texts(at.caption)
    assert len(at.dataframe[0].value) == TOP_N


def test_page_gem_column_is_a_checkbox(tables, choices):
    als = als_model(choices)
    user_id = player_of_tier(tables, 'warm', with_model=als)
    at = select_model(run_page(user_id), choices, als)
    assert not at.exception
    gems = at.dataframe[0].value['Hidden gem']
    assert gems.dtype == bool
    column = json.loads(at.dataframe[0].proto.columns)['Hidden gem']
    assert column['label'] == '💎 Gem' and column['type_config']['type'] == 'checkbox'
    assert f'{int(gems.sum())} of 20 are hidden gems' in texts(at.caption)
