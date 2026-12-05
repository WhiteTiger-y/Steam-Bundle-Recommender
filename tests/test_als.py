import numpy as np
import pytest

from models import als

PREFS = ('user_id string, item_id string, playtime_min long, play_status string, '
         'preference_weight double, is_explicit_negative boolean')


def prefs_frame(spark):
    return spark.createDataFrame([
        ('u', '10', 600, 'played', 1.0, False),    # liked, 10 hours
        ('u', '20', 30, 'played', 0.15, False),    # played a little
        ('u', '30', 0, 'unplayed', 0.0, False),    # owned, never played
        ('u', '40', 60, 'played', 0.0, True),      # played, negative review
    ], PREFS)


def ratings_of(frame):
    return {r.item_id: round(r.rating, 4) for r in frame.collect()}


def test_ratings_keep_positives_and_add_negatives_only_on_request(spark):
    prefs = prefs_frame(spark)
    assert ratings_of(als.als_ratings(prefs, 'preference_weight')) == {'10': 1.0, '20': 0.15}
    assert ratings_of(als.als_ratings(prefs, 'log_hours')) == {
        '10': round(np.log1p(10.0), 4), '20': round(np.log1p(0.5), 4), '40': round(np.log1p(1.0), 4)}
    assert ratings_of(als.als_ratings(prefs, 'preference_weight', negative_value=0.5)) == {
        '10': 1.0, '20': 0.15, '30': -0.5, '40': -0.5}
    with pytest.raises(ValueError):
        als.als_ratings(prefs, 'stars')


def test_model_name_is_readable():
    assert als.model_name(dict(option='log_hours', rank=64, alpha=10, negative=0.0)) == 'als_log_hours_r64_a10'
    assert als.model_name(dict(option='log_hours', rank=64, alpha=2.5, negative=0.5)) == 'als_log_hours_r64_a2.5_neg0.5'


def test_score_top_k_skips_excluded_and_orders_by_score():
    users = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    items = np.array([[3.0, 0.0], [2.0, 1.0], [0.0, 3.0], [1.0, 2.0]], dtype=np.float32)
    cols, scores = als.score_top_k(users, items, 3, np.array([0, 1]), np.array([0, 2]), block=1)
    assert cols[0].tolist() == [1, 3, 2]          # item 0 excluded for user 0
    assert cols[1].tolist() == [3, 1, 0]          # item 2 excluded for user 1
    assert np.all(np.diff(scores, axis=1) <= 0)
    cols, _ = als.score_top_k(users, items[:2], 3, np.array([0]), np.array([0]))
    assert cols[0].tolist() == [1, -1, -1]        # fewer candidates than k


def test_fold_in_matches_spark_user_factors(spark):
    """Folding a trained player back in against the final game factors must give
    the factors Spark itself computed for that player (its last step solves users)."""
    rng = np.random.default_rng(1)
    rows = []
    for u in range(30):
        for g in rng.choice(40, size=8, replace=False):
            rows.append((f'p{u:02d}', str(100 + g), float(rng.choice([1.0, 0.7, 0.15, -0.5]))))
    ratings = spark.createDataFrame(rows, 'user_id string, item_id string, rating float')
    fm = als.fit_als(ratings, rank=6, reg_param=0.1, alpha=5.0, max_iter=8)
    for user in ['p00', 'p07', 'p21']:
        mine = [(fm.item_pos[g], r) for (u, g, r) in rows if u == user]
        folded = als.fold_in(fm.item_vecs, [m[0] for m in mine], [m[1] for m in mine], 0.1, 5.0)
        np.testing.assert_allclose(folded, fm.user_vecs[fm.user_pos[user]], rtol=1e-3, atol=1e-4)


def test_recommend_excludes_owned_and_non_candidates(spark):
    fm = als.FactorModel(['a', 'b'], [[1.0, 0.0], [0.0, 1.0]], ['1', '2', '3', '4'],
                         [[3.0, 0.0], [2.0, 1.0], [0.0, 3.0], [1.0, 2.0]], {})
    users = spark.createDataFrame([('a',), ('b',), ('nobody',)], 'user_id string')
    candidates = spark.createDataFrame([('1',), ('2',), ('3',)], 'item_id string')
    owned = spark.createDataFrame([('a', '1'), ('b', '9')], 'user_id string, item_id string')
    recs = {(r.user_id, r.rank): r.item_id for r in als.recommend(fm, users, candidates, owned, 2).collect()}
    assert recs == {('a', 1): '2', ('a', 2): '3', ('b', 1): '3', ('b', 2): '2'}


def test_keep_known_games_keeps_n_positive_games_per_player():
    import pandas as pd
    history = pd.DataFrame({'user_id': ['a'] * 5 + ['b'] * 2,
                            'item_id': ['1', '2', '3', '4', '5', '1', '2'],
                            'rating': [1.0, 0.7, 0.15, 0.4, -0.5, 1.0, 0.7]})
    kept = als.keep_known_games(history, 3)
    assert kept.groupby('user_id').size().to_dict() == {'a': 3, 'b': 2}
    assert (kept['rating'] > 0).all()
    assert kept.equals(als.keep_known_games(history.sample(frac=1.0, random_state=3), 3))


def test_sample_players_is_deterministic_and_respects_min_played(spark):
    tiers = spark.createDataFrame([(f'p{i}', i % 20) for i in range(400)], 'user_id string, train_played_games long')
    users = spark.createDataFrame([(f'p{i}',) for i in range(300)], 'user_id string')
    first = {r.user_id for r in als.sample_players(tiers, users, 10, 0.5).collect()}
    again = {r.user_id for r in als.sample_players(tiers, users, 10, 0.5).collect()}
    assert first == again and 40 < len(first) < 110
    assert all(int(u[1:]) < 300 and int(u[1:]) % 20 >= 10 for u in first)


def test_gem_multiplier_fades_with_players():
    m = als.gem_multiplier([0, 100, 1000, 10000], strength=0.5, k=100)
    np.testing.assert_allclose(m, [1.5, 1.25, 1 + 0.5 * 100 / 1100, 1 + 0.5 * 100 / 10100])
    assert np.all(np.diff(m) < 0)


def test_item_multiplier_lifts_lesser_known_games_into_the_list():
    users = np.array([[1.0]], dtype=np.float32)
    items = np.array([[1.0], [0.8], [-0.5]], dtype=np.float32)   # popular, niche, disliked
    plain, _ = als.score_top_k(users, items, 1)
    boosted, scores = als.score_top_k(users, items, 3, item_multiplier=np.array([1.0, 1.5, 3.0], dtype=np.float32))
    assert plain[0].tolist() == [0]
    assert boosted[0].tolist() == [1, 0, 2]          # 0.8 x 1.5 = 1.2 beats 1.0
    assert scores[0, 2] == np.float32(-0.5)          # negative scores are not multiplied


def test_demo_library_ratings_follow_the_cleaning_rules():
    import pandas as pd
    from models.recommend_steam_id import library_ratings
    config = {'preference_weights': {'both_playtime_signals': 0.7, 'long_playtime_relative_engagement': 0.4,
                                     'played_low_evidence': 0.15},
              'engagement_percentile_cutoff': 0.6, 'long_playtime_threshold_minutes': 120}
    library = pd.DataFrame({'item_id': ['a', 'b', 'c', 'd'], 'playtime_min': [3000, 200, 10, 0]})
    signals = pd.DataFrame({'item_id': ['a', 'b', 'c'],
                            'game_minutes': [np.array([10, 50, 100]), np.array([100, 500, 900]), np.array([5, 20])],
                            'typical_log': [np.log1p(50), np.log1p(500), np.log1p(10)]})
    rated = library_ratings(library, signals, 'preference_weight', config).set_index('item_id')['rating']
    assert rated.to_dict() == {'a': 0.7, 'b': 0.15, 'c': 0.15}      # unplayed d is left out
    logs = library_ratings(library, None, 'log_hours', config).set_index('item_id')['rating']
    assert round(logs['a'], 4) == round(np.log1p(50.0), 4)


def test_blend_trusts_als_more_as_history_grows(spark):
    als_recs = spark.createDataFrame([('new', 'niche', 1), ('new', 'hit', 2), ('old', 'niche', 1), ('old', 'hit', 2)],
                                     'user_id string, item_id string, rank int')
    pop_recs = spark.createDataFrame([('new', 'hit', 1), ('new', 'other', 2), ('old', 'hit', 1), ('old', 'other', 2)],
                                     'user_id string, item_id string, rank int')
    history = spark.createDataFrame([('new', 1), ('old', 1000)], 'user_id string, n long')
    blended = als.blend_lists(als_recs, pop_recs, history, k_weight=10, k=2, depth=10)
    first = {r.user_id: r.item_id for r in blended.filter('rank = 1').collect()}
    assert first == {'new': 'hit', 'old': 'niche'}     # new player follows popularity, experienced one ALS
    pure = als.blend_lists(als_recs, pop_recs, history, k_weight=0, k=2, depth=10)
    assert {r.user_id: r.item_id for r in pure.filter('rank = 1').collect()} == {'new': 'niche', 'old': 'niche'}
    ranks = sorted((r.user_id, r.rank) for r in blended.collect())
    assert ranks == [('new', 1), ('new', 2), ('old', 1), ('old', 2)]
