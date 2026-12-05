import pytest

from evaluation import harness

TRAIN = 'user_id string, item_id string, playtime_min long'


def popularity_frame(spark):
    # Popularity order: a > b > c > d > e. e is an Action game nobody plays.
    return spark.createDataFrame([
        ('a', ['RPG'], 50, 60), ('b', ['Action'], 40, 40), ('c', ['RPG'], 30, 30),
        ('d', ['Action'], 20, 20), ('e', ['Action'], 0, 0),
    ], 'item_id string, genres_clean array<string>, train_players long, train_owners long')


def as_lists(recs):
    result = {}
    for r in sorted(recs.collect(), key=lambda r: (r.user_id, r.rank)):
        result.setdefault(r.user_id, []).append(r.item_id)
    return result


def test_item_popularity_counts_training_players_of_recommendable_games(spark):
    train = spark.createDataFrame([('u', 'a', 10), ('v', 'a', 0), ('v', 'b', 5), ('v', 'x', 5)], TRAIN)
    groups = spark.createDataFrame([('a', [], True), ('b', [], True), ('c', [], True), ('x', [], False)],
                                   'item_id string, genres_clean array<string>, can_recommend boolean')
    rows = {r.item_id: (r.train_players, r.train_owners) for r in harness.item_popularity(train, groups).collect()}
    assert rows == {'a': (1, 2), 'b': (1, 1), 'c': (0, 0)}


def test_global_popularity_skips_owned_games_and_fills_k(spark):
    owned = spark.createDataFrame([('u', 'a', 5), ('u', 'c', 0), ('v', 'z', 5)], TRAIN)
    users = spark.createDataFrame([('u',), ('v',), ('w',)], 'user_id string')
    lists = as_lists(harness.global_popularity(users, popularity_frame(spark), owned, 3))
    assert lists == {'u': ['b', 'd', 'e'], 'v': ['a', 'b', 'c'], 'w': ['a', 'b', 'c']}


def test_genre_popularity_uses_main_genre_then_global(spark):
    owned = spark.createDataFrame([('u', 'b', 5)], TRAIN)
    users = spark.createDataFrame([('u',), ('new',)], 'user_id string')
    genre_scores = spark.createDataFrame([('u', 'Action', 3, 2.0), ('u', 'RPG', 1, 1.0)],
                                         'user_id string, genre string, played_games long, exposure_weight double')
    lists = as_lists(harness.genre_popularity(users, popularity_frame(spark), genre_scores, owned, 4))
    assert lists['u'] == ['d', 'e', 'a', 'c']        # Action games first, owned b skipped
    assert lists['new'] == ['a', 'b', 'c', 'd']      # no genre profile: global popularity


def test_evaluate_hit_rate_ndcg_and_answer_sets(spark):
    targets = spark.createDataFrame([
        ('u1', 'b', 'validation', True, True, True, 'mid'), ('u2', 'd', 'validation', True, False, False, 'niche'),
        ('u3', 'q', 'validation', False, False, False, 'niche'), ('u4', 'a', 'validation', True, True, True, 'popular'),
    ], 'user_id string, item_id string, split string, can_recommend boolean, can_bundle boolean, strong_target boolean, '
       'popularity_band string')
    tiers = spark.createDataFrame([('u1', '3-9'), ('u2', '3-9'), ('u3', '20+'), ('u4', '20+')],
                                  'user_id string, eval_group string')
    train = spark.createDataFrame([('u1', 'z', 5)], TRAIN)
    recs = spark.createDataFrame([('u1', 'a', 1), ('u1', 'b', 2), ('u2', 'a', 1), ('u2', 'b', 2),
                                  ('u3', 'a', 1)], 'user_id string, item_id string, rank int')
    tables = {'targets': targets, 'tiers': tiers, 'train': train,
              'games_report': {'games': {'split_on_merged_ids': True}}}
    result = harness.evaluate(recs, tables, popularity_frame(spark), 'validation', [1, 2], [25, 45], 'test_model')
    metric = {(m['players'], m['answer_set']): m for m in result['metrics']}
    everyone = metric[('all players', 'all')]
    assert everyone['answers'] == 4 and everyone['hit@1'] == 0 and everyone['hit@2'] == pytest.approx(0.25)
    assert everyone['ndcg@2'] == pytest.approx(harness.ndcg_single(2, 2) / 4)
    assert metric[('all players', 'recommendable')]['answers'] == 3
    assert metric[('all players', 'bundle')]['answers'] == 2 and metric[('all players', 'bundle')]['hit@2'] == 0.5
    assert metric[('all players', 'strong')]['hit@2'] == pytest.approx(0.5)
    assert metric[('all players', 'less_popular')]['answers'] == 3
    assert metric[('all players', 'less_popular')]['hit@2'] == pytest.approx(1 / 3)   # u1 finds b
    assert metric[('3-9', 'all')]['hit@2'] == pytest.approx(0.5)
    assert result['players_with_short_lists'] == 2   # u3 has one game, u4 none
    assert result['beyond_accuracy']['@1']['catalog_coverage'] == pytest.approx(1 / 5)
    assert result['beyond_accuracy']['@1']['little_known_share'] == 0
    # Top 2: a (50 players, popular) three times, b (40, mid) twice.
    at2 = result['beyond_accuracy']['@2']
    assert at2['popular_share'] == pytest.approx(3 / 5) and at2['mid_share'] == pytest.approx(2 / 5)


def test_evaluate_rejects_owned_or_unrecommendable_games(spark):
    targets = spark.createDataFrame([('u', 'b', 'validation', True, True, True, 'mid')],
                                    'user_id string, item_id string, split string, can_recommend boolean, '
                                    'can_bundle boolean, strong_target boolean, popularity_band string')
    tables = {'targets': targets, 'tiers': spark.createDataFrame([('u', '3-9')], 'user_id string, eval_group string'),
              'train': spark.createDataFrame([('u', 'a', 5)], TRAIN), 'games_report': {'games': {}}}
    owned = spark.createDataFrame([('u', 'a', 1)], 'user_id string, item_id string, rank int')
    with pytest.raises(AssertionError, match='owned'):
        harness.evaluate(owned, tables, popularity_frame(spark), 'validation', [1], [100, 1000], 'm')
    unknown = spark.createDataFrame([('u', 'zz', 1)], 'user_id string, item_id string, rank int')
    with pytest.raises(AssertionError, match='not recommendable'):
        harness.evaluate(unknown, tables, popularity_frame(spark), 'validation', [1], [100, 1000], 'm')
