import numpy as np
import pandas as pd
import pytest

from models import insights


def test_diversity_is_zero_for_same_genres_and_one_for_disjoint():
    same = [frozenset({'Action'})] * 3
    apart = [frozenset({'Action'}), frozenset({'RPG'}), frozenset({'Puzzle'})]
    assert insights.intra_list_diversity(same) == 0.0
    assert insights.intra_list_diversity(apart) == 1.0
    assert insights.intra_list_diversity(apart[:1]) is None


def test_list_diversity_per_list():
    lists = pd.DataFrame({'user_id': ['u', 'u', 'v', 'v'], 'item_id': ['a', 'b', 'a', 'c']})
    genres = pd.Series({'a': ['Action', 'Indie'], 'b': ['Action'], 'c': ['RPG']})
    got = insights.list_diversity(lists, genres, ['user_id']).set_index('user_id')
    assert got.loc['u', 'ild'] == pytest.approx(0.5)
    assert got.loc['v', 'ild'] == 1.0
    assert got.loc['v', 'distinct_genres'] == 3


def test_gini_equal_and_concentrated():
    assert insights.gini([5, 5, 5, 5]) == 0.0
    assert insights.gini([0, 0, 0, 100]) == pytest.approx(0.75)


def test_bands_follow_the_edges():
    assert insights.band_of([5, 100, 999, 1000], [100, 1000]).tolist() == ['niche', 'mid', 'mid', 'popular']


def test_adjusted_rand_index_ignores_label_names():
    assert insights.adjusted_rand_index([0, 0, 1, 1, 2], [5, 5, 7, 7, 9]) == pytest.approx(1.0)
    assert insights.adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]) < 0.1


def test_segment_names_are_readable_and_unique():
    profile = pd.DataFrame({'library_games': [100, 10, 10], 'hours': [500, 50, 50], 'backlog_share': [0.6, 0.2, 0.2],
                            'top_game_share': [0.1, 0.6, 0.6], 'genre_RPG': [0.1, 0.8, 0.8]}, index=[0, 1, 2])
    overall = pd.Series({'library_games': 30, 'hours': 200, 'backlog_share': 0.35, 'top_game_share': 0.3,
                         'genre_RPG': 0.3})
    names = insights.name_segments(profile, overall, ['genre_RPG'])
    assert names[0] == 'Big library, big backlog'
    assert names[1].startswith('Small library, plays most of it, one-game focus, RPG fans')
    assert len(set(names.values())) == 3


BUNDLES = pd.DataFrame({
    'user_id': ['u'] * 6 + ['v'] * 3,
    'model': ['gem'] * 9,
    'bundle_rank': [1, 1, 1, 2, 2, 2, 1, 1, 1],
    'item_id': ['a', 'b', 'c', 'd', 'e', 'f', 'a', 'e', 'f'],
    'list_price': [20.0, 10.0, 10.0, 5.0, 5.0, 10.0, 20.0, 5.0, 10.0],
    'list_total': [40.0] * 3 + [20.0] * 3 + [35.0] * 3,
    'bundle_price': [30.0] * 3 + [15.0] * 3 + [26.25] * 3,
    'bundle_reason': ['x', 'x', 'x', None, None, None, None, None, None],
})
GENRES = pd.Series({'a': ['Action'], 'b': ['RPG'], 'c': ['Action'], 'd': ['Indie'], 'e': ['Indie'], 'f': ['Indie']})
BANDS = pd.Series({'a': 'popular', 'b': 'mid', 'c': 'niche', 'd': 'popular', 'e': 'mid', 'f': 'mid'})


def test_bundle_stats():
    t = insights.bundle_stats(BUNDLES, GENRES, BANDS).loc['gem']
    assert t['bundles'] == 3 and t['players'] == 2
    assert t['with_coplay_reason'] == pytest.approx(1 / 3)
    assert t['genres_per_bundle'] == pytest.approx((2 + 1 + 2) / 3)
    assert t['lesser_known_games'] == pytest.approx(6 / 9)


def test_revenue_scenario_uses_top_bundles_only():
    r = insights.revenue_scenario(BUNDLES, BANDS, [0.1]).iloc[0]
    assert r['spend'] == pytest.approx(0.1 * (30.0 + 26.25))
    paid_lesser = (10 + 10) * 0.75 + (5 + 10) * 0.75
    paid_all = 40 * 0.75 + 35 * 0.75
    assert r['lesser_known_share'] == pytest.approx(paid_lesser / paid_all)


def test_wilson_interval_known_values():
    # 10 hits in 20: the textbook Wilson 95% interval
    assert insights.wilson_interval(0.5, 20) == pytest.approx((0.2993, 0.7007), abs=1e-4)


def test_wilson_interval_stays_inside_zero_and_one_and_narrows():
    low, high = insights.wilson_interval(0.0, 50)
    assert low == pytest.approx(0.0) and 0 < high < 0.1
    low, high = insights.wilson_interval(1.0, 50)
    assert 0.9 < low < 1 and high == pytest.approx(1.0)
    small, big = insights.wilson_interval(0.3, 100), insights.wilson_interval(0.3, 10000)
    assert big[1] - big[0] < small[1] - small[0]


def test_wilson_interval_rejects_bad_input():
    with pytest.raises(ValueError):
        insights.wilson_interval(0.5, 0)
    with pytest.raises(ValueError):
        insights.wilson_interval(1.5, 10)


def test_unpaired_difference():
    diff, low, high = insights.unpaired_difference(0.6, 100, 0.5, 100)
    assert diff == pytest.approx(0.1)
    assert (high - low) / 2 == pytest.approx(1.95996 * (0.0049) ** 0.5, abs=1e-5)
    _, low, high = insights.unpaired_difference(0.4, 500, 0.4, 500)
    assert low == pytest.approx(-high)
