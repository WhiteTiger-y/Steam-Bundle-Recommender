import numpy as np
import pandas as pd

from models import als, reasons

PLAYERS = pd.Series({'big': 50_000, 'mid': 400, 'tiny': 12})


def test_als_reasons_mark_lesser_known_games_as_gems():
    got = reasons.als_reasons(['big', 'mid', 'tiny', 'unknown'], PLAYERS, 1000)
    assert got.tolist() == ['similar_players', 'hidden_gem', 'hidden_gem', 'hidden_gem']


def test_blend_reasons_follow_the_bigger_part():
    got = reasons.blend_reasons(['big', 'mid', 'big', 'mid'], [0.6, 0.3, 0.2, 0.0], [0.4, 0.3, 0.5, 0.0],
                                PLAYERS, 1000)
    assert got.tolist() == ['similar_players', 'hidden_gem', 'popular', 'popular']


def test_genre_reasons_need_the_main_genre():
    got = reasons.genre_reasons([['Action', 'Indie'], ['RPG'], ['Action'], None], ['Indie', 'Action', None, 'RPG'])
    assert got.tolist() == ['genre_match', 'popular', 'popular', 'popular']


def test_because_points_to_the_closest_liked_game_never_itself():
    item_ids = ['a', 'b', 'c', 'd']
    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32)
    picks = pd.DataFrame({'user_id': ['u', 'u', 'v', 'w'], 'item_id': ['b', 'd', 'a', 'a']})
    liked = pd.DataFrame({'user_id': ['u', 'u', 'v'], 'item_id': ['a', 'c', 'a']})
    got = reasons.because_items(item_ids, vecs, picks, liked)
    assert got.tolist() == ['a', 'c', None, None]   # v only liked the pick itself; w liked nothing


def test_check_lists_catches_owned_gaps_and_unknown_games():
    recs = pd.DataFrame({'user_id': ['u', 'u', 'v'], 'model': ['m'] * 3, 'rank': [1, 2, 1],
                         'item_id': ['a', 'b', 'c'], 'reason_type': ['popular'] * 3})
    owned = pd.DataFrame({'user_id': ['x'], 'item_id': ['a']})
    assert reasons.check_lists(recs, owned, {'a', 'b', 'c'}, 20) == []
    bad = recs.assign(rank=[1, 3, 1], reason_type=['popular', 'vibes', 'popular'])
    problems = reasons.check_lists(bad, pd.DataFrame({'user_id': ['v'], 'item_id': ['c']}), {'a', 'b'}, 20)
    assert len(problems) == 4


def test_blend_parts_add_up_to_the_score(spark):
    a = spark.createDataFrame([('u', 'x', 1), ('u', 'y', 2)], 'user_id string, item_id string, rank int')
    p = spark.createDataFrame([('u', 'z', 1), ('u', 'x', 2)], 'user_id string, item_id string, rank int')
    h = spark.createDataFrame([('u', 10)], 'user_id string, n long')
    rows = als.blend_lists(a, p, h, 10, 3, depth=4, keep_parts=True).collect()
    for r in rows:
        assert abs(r.als_part + r.pop_part - r.score) < 1e-9
    assert {r.item_id for r in rows} == {'x', 'y', 'z'}
    assert set(als.blend_lists(a, p, h, 10, 3, depth=4).columns) == {'user_id', 'item_id', 'rank', 'score'}
