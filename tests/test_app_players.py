"""Player lookup logic (app/players.py) on the mock data, and the lookup page in Streamlit's AppTest."""
import random

import pandas as pd
import pytest

from app import contract, settings
from app.data import PLAYER_KEY
from app.players import (filter_players, find_player, player_summary, random_player, tier_counts,
                         tier_descriptions)

HOME = str(settings.ROOT / 'app' / 'Home.py')
LOOKUP_PAGE = 'pages/1_Player_lookup.py'  # relative to Home.py


@pytest.fixture(scope='module')
def profile():
    return contract.read_table(settings.MOCK_DATA_DIR, 'player_profile')


def first_of_tier(profile, tier):
    return profile[profile['user_tier'] == tier].iloc[0]


# --- filtering -----------------------------------------------------------------

def test_filter_without_arguments_keeps_everyone_sorted(profile):
    rows = filter_players(profile)
    assert len(rows) == len(profile)
    assert rows['user_id'].is_monotonic_increasing


def test_filter_by_tiers(profile):
    rows = filter_players(profile, tiers=['cold', 'warm'])
    assert set(rows['user_tier']) == {'cold', 'warm'}
    assert len(rows) == profile['user_tier'].isin(['cold', 'warm']).sum()


def test_filter_by_query_ignores_case_and_spaces(profile):
    target = profile['user_id'].iloc[0]
    rows = filter_players(profile, query=f'  {target[1:7].upper()} ')
    assert target in set(rows['user_id'])
    assert rows['user_id'].str.contains(target[1:7], regex=False).all()


def test_filter_query_is_not_a_regex(profile):
    assert filter_players(profile, query='.*').empty


def test_filter_with_no_match_is_empty(profile):
    assert filter_players(profile, tiers=['warm'], query='zzz').empty


def test_tier_counts_cover_every_tier(profile):
    counts = tier_counts(profile)
    assert list(counts.index) == list(contract.USER_TIERS)
    assert counts.sum() == len(profile)
    assert tier_counts(profile[profile['user_tier'] == 'warm'])['cold'] == 0


# --- random pick ---------------------------------------------------------------

def test_random_player_avoids_the_current_one():
    rng = random.Random(0)
    assert {random_player(['a', 'b'], current='a', rng=rng) for _ in range(20)} == {'b'}


def test_random_player_edge_cases():
    assert random_player([]) is None
    assert random_player(['a'], current='a') == 'a'
    assert random_player(['a', 'b'], current='zzz', rng=random.Random(1)) in {'a', 'b'}


# --- tier descriptions ---------------------------------------------------------

def test_tier_descriptions_cover_every_tier():
    assert set(tier_descriptions()) == set(contract.USER_TIERS)


def test_tier_descriptions_follow_the_edges():
    d = tier_descriptions((3, 10))
    assert d['cold'] == 'Has played fewer than 3 games.'
    assert d['medium'] == 'Has played 3 to 9 games.'
    assert d['warm'] == 'Has played 10 games or more.'
    s = player_summary(pd.Series({'user_id': 'u000000000000', 'user_tier': 'warm', 'library_owned_games': 12,
                                  'library_played_games': 10, 'library_unplayed_games': 2,
                                  'backlog_share': 2 / 12, 'eval_group': '10-19'}), edges=(3, 10))
    assert s['tier_description'] == d['warm']


def test_user_tier_edges_come_from_the_config():
    import json
    example = json.loads((settings.ROOT / 'config' / 'local.example.json').read_text(encoding='utf-8'))
    assert settings.user_tier_edges(example) == tuple(example['user_tier_edges'])
    assert settings.user_tier_edges() == tuple(settings.pipeline_config()['user_tier_edges'])


def test_local_config_overrides_the_example(tmp_path):
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config' / 'local.example.json').write_text('{"user_tier_edges": [5, 20], "mode": "sample"}')
    assert settings.user_tier_edges(settings.pipeline_config(tmp_path)) == (5, 20)
    (tmp_path / 'config' / 'local.json').write_text('{"user_tier_edges": [4, 15]}')
    config = settings.pipeline_config(tmp_path)
    assert settings.user_tier_edges(config) == (4, 15) and config['mode'] == 'sample'


@pytest.mark.parametrize('bad', [None, [5], [20, 5], [5, 5], [0, 5], [5.0, 20], [5, 20, 30], '5,20'])
def test_bad_user_tier_edges_are_rejected(bad):
    with pytest.raises(ValueError, match='user_tier_edges'):
        settings.user_tier_edges({} if bad is None else {'user_tier_edges': bad})


# --- one player ----------------------------------------------------------------

def test_find_player(profile):
    user_id = profile['user_id'].iloc[3]
    assert find_player(profile, user_id)['user_id'] == user_id
    assert find_player(profile, 'u000000000000') is None
    assert find_player(profile, None) is None


def test_summary_of_a_played_library(profile):
    row = first_of_tier(profile, 'warm')
    s = player_summary(row)
    assert s['tier'] == 'warm' and s['tier_description'] == tier_descriptions()['warm']
    assert s['owned_games'] == row['library_owned_games']
    assert s['unknown_games'] == s['owned_games'] - s['played_games'] - s['unplayed_games'] >= 0
    assert s['backlog_share'] == pytest.approx(row['backlog_share'])
    assert s['note'] is None
    assert all(not isinstance(v, float) or not pd.isna(v) for v in s.values())


def test_summary_of_no_games(profile):
    s = player_summary(first_of_tier(profile, 'no_games'))
    assert s['owned_games'] == s['played_games'] == s['unplayed_games'] == 0
    assert s['backlog_share'] is None
    assert 'owns no games' in s['note']


def test_summary_of_an_unplayed_library(profile):
    s = player_summary(first_of_tier(profile, 'unplayed_library'))
    assert s['owned_games'] > 0 and s['played_games'] == 0
    assert 'played none' in s['note']


def test_summary_without_eval_group(profile):
    row = profile[profile['eval_group'].isna()].iloc[0]
    assert player_summary(row)['eval_group'] is None


# --- the page ------------------------------------------------------------------

def run_page(player=None):
    """The lookup page as users reach it: Home.py is the entrypoint (page links need it)."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(HOME, default_timeout=30)
    if player is not None:
        at.session_state[PLAYER_KEY] = player
    return at.switch_page(LOOKUP_PAGE).run()


def test_page_loads_with_no_player_chosen():
    at = run_page()
    assert not at.exception
    assert any('Pick a player' in i.value for i in at.info)


def test_page_shows_the_chosen_player(profile):
    row = first_of_tier(profile, 'medium')
    at = run_page(row['user_id'])
    assert not at.exception
    assert at.selectbox[0].value == row['user_id']
    assert at.metric[0].value == 'medium'


@pytest.mark.parametrize('tier', ['no_games', 'unplayed_library'])
def test_page_explains_empty_libraries(profile, tier):
    at = run_page(first_of_tier(profile, tier)['user_id'])
    assert not at.exception
    assert len(at.info) == 1


def test_selecting_a_player_stores_it(profile):
    at = run_page()
    user_id = profile['user_id'].iloc[5]
    at.selectbox[0].select(user_id).run()
    assert not at.exception
    assert at.session_state[PLAYER_KEY] == user_id


def test_random_button_picks_a_player_in_the_filter(profile):
    at = run_page()
    at.multiselect[0].select('warm').run()
    at.button[0].click().run()
    assert not at.exception
    chosen = at.session_state[PLAYER_KEY]
    assert find_player(profile, chosen)['user_tier'] == 'warm'
    assert at.selectbox[0].value == chosen
