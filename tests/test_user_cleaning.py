import math

import pytest

from conftest import load_notebook_module

users_step = load_notebook_module('cleaning/03_user_cleaning.py', 'user_cleaning')

USERS = 'user_id string, identity_conflict boolean'
REVIEWS = 'user_id string, item_id string, review_recommend boolean, review_conflict boolean, has_review boolean'


def test_twin_apps_become_one_game_with_summed_minutes(spark):
    interactions = spark.createDataFrame([
        ('u', '1', 100, 0, False, False, False), ('u', '2', 50, 10, False, False, False),   # same game
        ('u', '3', None, None, True, False, False), ('u', '4', 30, 0, False, False, False),  # same game, one unknown
        ('u', '9', 500, 0, False, False, False),                                           # a test server
    ], 'user_id string, item_id string, playtime_min long, recent_min long, playtime_conflict boolean, '
       'high_playtime_flag boolean, recent_exceeds_lifetime boolean')
    catalog = spark.createDataFrame([('1', '1', True), ('2', '1', True), ('3', '3', True), ('4', '3', True),
                                     ('9', '9', False)], 'item_id string, game_group_id string, is_game boolean')
    groups = spark.createDataFrame([('1', 'A', ['Action'], [], True, True, True, None),
                                    ('3', 'B', ['RPG'], [], True, False, False, '3')],
                                   'game_group_id string, name string, genres_clean array<string>, '
                                   'tags array<string>, can_recommend boolean, can_bundle boolean, '
                                   'metadata_available boolean, co_owned_set_id string')
    rows = {r.item_id: r for r in users_step.game_interactions(interactions, catalog, groups).collect()}
    assert set(rows) == {'1', '3'}
    assert rows['1'].playtime_min == 150 and rows['1'].source_item_count == 2 and not rows['1'].playtime_partial
    assert rows['3'].playtime_min == 30 and rows['3'].playtime_partial and rows['3'].playtime_conflict
    assert rows['1'].genres == ['Action'] and rows['1'].play_status == 'played'
    assert rows['1'].can_bundle and rows['3'].co_owned_set_id == '3'


def test_reviews_of_twin_apps_resolve_together(spark):
    records = spark.createDataFrame([
        ('u', '1', True, '2015-01-01', False, False, 1), ('u', '2', False, '2016-01-01', False, False, 2),
        ('u', '9', True, '2016-01-01', False, False, 3),
    ], 'user_id string, item_id string, review_recommend boolean, effective_date string, recommend_invalid boolean, '
       'date_incomplete boolean, source_line long')
    catalog = spark.createDataFrame([('1', '1', True), ('2', '1', True), ('9', '9', False)],
                                    'item_id string, game_group_id string, is_game boolean')
    rows = {r.item_id: r for r in users_step.clean_reviews(users_step.game_review_records(records, catalog)).collect()}
    assert set(rows) == {'1'}
    assert rows['1'].review_recommend is False and rows['1'].review_changed and not rows['1'].review_conflict


def test_review_conflict_and_missing_year(spark):
    schema = 'user_id string, item_id string, review_recommend boolean, effective_date string, recommend_invalid boolean, date_incomplete boolean, source_line long'
    source = spark.createDataFrame([
        ('u', '1', True, '2015-01-01', False, False, 1),
        ('u', '1', False, '2016-01-01', False, False, 2),
        ('u', '2', True, None, False, True, 3),
        ('u', '2', False, '2016-01-01', False, False, 4),
        ('u', '3', True, '2016-01-01', False, False, 5),
        ('u', '3', False, '2016-01-01', False, False, 6),
        ('u', '4', None, None, True, True, 7),
    ], schema)
    result = {r.item_id: r for r in users_step.clean_reviews(source).collect()}
    assert result['1'].review_recommend is False and not result['1'].review_conflict
    assert result['2'].review_conflict and result['2'].review_recommend is None
    assert result['3'].review_conflict
    assert result['4'].review_recommend is None


def test_split_determinism_and_minimum(spark, config):
    interactions = spark.createDataFrame([('u', str(i), i, None) for i in range(7)]+[('sparse', '9', 4, None)],
                                         'user_id string, item_id string, playtime_min long, co_owned_set_id string')
    users = spark.createDataFrame([('u', False), ('sparse', False)], USERS)
    first = users_step.make_split(interactions, users, config)
    second = users_step.make_split(interactions.repartition(2), users, config)
    assert first.exceptAll(second).count() == 0
    values = {(r.user_id, r.item_id): r.split for r in first.collect()}
    assert values[('u', '0')] == 'train'
    assert values[('sparse', '9')] == 'train'
    assert sum(x == 'validation' for x in values.values()) == 1
    assert sum(x == 'test' for x in values.values()) == 1


def test_games_handed_out_together_are_never_hidden(spark, config):
    rows = [('u', str(i), 10 + i, None) for i in range(5)] + [('u', 'p1', 50, 'p'), ('u', 'p2', 60, 'p')]
    rows += [('few', 'a', 10, None), ('few', 'b', 10, None), ('few', 'p1', 10, 'p'), ('few', 'p2', 10, 'p'),
             ('few', 'c', 10, None)]
    interactions = spark.createDataFrame(rows, 'user_id string, item_id string, playtime_min long, co_owned_set_id string')
    users = spark.createDataFrame([('u', False), ('few', False)], USERS)
    values = {(r.user_id, r.item_id): r.split for r in users_step.make_split(interactions, users, config).collect()}
    assert values[('u', 'p1')] == 'train' and values[('u', 'p2')] == 'train'
    assert sum(v != 'train' for (u, _), v in values.items() if u == 'u') == 2
    # Only three games outside the package: too few to hide two.
    assert all(v == 'train' for (u, _), v in values.items() if u == 'few')


def test_percentile_ties_labels_and_weights(spark, config):
    cfg = {**config, 'min_user_played_games': 2, 'min_game_players': 2,
           'user_percentile_shrinkage': 0, 'game_typical_shrinkage': 0}
    train = spark.createDataFrame([
        ('a', '1', 10), ('a', '2', 100), ('a', '3', 0),
        ('b', '1', 10), ('b', '2', 20), ('b', '3', 0),
    ], 'user_id string, item_id string, playtime_min long')
    users = spark.createDataFrame([('a', False), ('b', False)], USERS)
    signals = users_step.engagement_signals(train, users, cfg)
    scores = {(r.user_id, r.item_id): r for r in signals.collect()}
    assert scores[('a', '1')].game_engagement_percentile == 0
    assert scores[('b', '1')].game_engagement_percentile == 0
    assert scores[('a', '2')].user_relative_percentile == 1
    assert scores[('a', '2')].game_engagement_percentile == 1
    reviews = spark.createDataFrame([('a', '1', True, False, True), ('b', '2', False, False, True)], REVIEWS)
    result = {(r.user_id, r.item_id): r for r in users_step.preference_labels(train, signals, reviews, cfg).collect()}
    expected = {
        ('a', '1'): ('like', 'explicit_like', 1.0),
        ('b', '2'): ('not_like', 'explicit_not_like', 0.0),
        ('a', '2'): ('inferred_like', 'both_playtime_signals', 0.7),
        ('b', '1'): ('unknown', 'played_low_evidence', 0.15),
        ('a', '3'): ('unknown', 'not_played', 0.0),
    }
    for key, (label, source, weight) in expected.items():
        assert (result[key].preference_label, result[key].label_source, result[key].preference_weight) == (label, source, weight)
    assert result[('b', '2')].is_explicit_negative and not result[('a', '3')].is_explicit_negative
    assert result[('a', '3')].like_value is None
    assert len(result) == train.count()


def test_relative_engagement_does_not_penalise_short_games(spark, config):
    cfg = {**config, 'min_user_played_games': 2, 'min_game_players': 2,
           'user_percentile_shrinkage': 0, 'game_typical_shrinkage': 0}
    rows = [(f'p{i}', 'short', 60) for i in range(3)] + [(f'q{i}', 'long', 3000) for i in range(3)]
    rows += [('u', 'short', 120), ('u', 'long', 1500)]   # twice the typical short game, half the typical long one
    train = spark.createDataFrame(rows, 'user_id string, item_id string, playtime_min long')
    users = spark.createDataFrame([(r[0], False) for r in rows], USERS).distinct()
    scores = {r.item_id: r for r in users_step.engagement_signals(train, users, cfg).filter("user_id = 'u'").collect()}
    assert scores['short'].user_relative_percentile == 1 and scores['long'].user_relative_percentile == 0
    assert scores['short'].user_engagement_percentile == 0   # the old raw-time rank preferred the long game
    assert scores['short'].relative_engagement == pytest.approx(math.log(121) - math.log(61))


def test_user_percentile_shrinks_toward_the_middle(spark, config):
    cfg = {**config, 'min_user_played_games': 2, 'min_game_players': 1,
           'user_percentile_shrinkage': 2, 'game_typical_shrinkage': 0}
    train = spark.createDataFrame([('u', '1', 10), ('u', '2', 100)], 'user_id string, item_id string, playtime_min long')
    users = spark.createDataFrame([('u', False)], USERS)
    scores = {r.item_id: r.user_relative_percentile for r in users_step.engagement_signals(train, users, cfg).collect()}
    # Each game is its own typical player, so both relative values are 0 and tie at rank 0: (2*0 + 2*0.5) / 4.
    assert scores == {'1': 0.25, '2': 0.25}


def test_long_playtime_rule_boundaries_and_review_priority(spark, config):
    cfg = {**config, 'long_playtime_threshold_minutes': 120, 'engagement_percentile_cutoff': 0.6}
    weights = cfg['preference_weights']
    cases = [
        # item, minutes, user relative rank, game rank, label, source
        ('fallback_missing_game', 121, 0.61, None, 'inferred_like', 'long_playtime_relative_engagement'),
        ('fallback_low_game', 180, 0.8, 0.2, 'inferred_like', 'long_playtime_relative_engagement'),
        ('equal_time', 120, 0.8, None, 'unknown', 'played_low_evidence'),
        ('equal_rank', 121, 0.6, None, 'unknown', 'played_low_evidence'),
        ('missing_rank', 240, None, 0.9, 'unknown', 'played_low_evidence'),
        ('short_but_both', 60, 0.6, 0.6, 'inferred_like', 'both_playtime_signals'),
        ('both_rules', 180, 0.8, 0.9, 'inferred_like', 'both_playtime_signals'),
        ('negative_vote', 180, 0.8, 0.9, 'not_like', 'explicit_not_like'),
        ('positive_vote', 180, 0.8, None, 'like', 'explicit_like'),
        ('conflict', 180, 0.8, None, 'unknown', 'unresolved_review_conflict'),
    ]
    train = spark.createDataFrame([('u', item, minutes) for item, minutes, *_ in cases],
                                  'user_id string, item_id string, playtime_min long')
    signals = spark.createDataFrame(
        [('u', item, user, game) for item, _, user, game, *_ in cases],
        'user_id string, item_id string, user_relative_percentile double, game_engagement_percentile double')
    reviews = spark.createDataFrame([('u', 'negative_vote', False, False, True), ('u', 'positive_vote', True, False, True),
                                     ('u', 'conflict', None, True, True)], REVIEWS)
    actual = {r.item_id: (r.preference_label, r.label_source, r.preference_weight)
              for r in users_step.preference_labels(train, signals, reviews, cfg).collect()}
    weight = lambda source: weights['played_low_evidence'] if source == 'unresolved_review_conflict' else weights[source]
    assert actual == {item: (label, source, weight(source)) for item, _, _, _, label, source in cases}


def test_genre_scores_split_units_and_separate_exposure_from_satisfaction(spark, config):
    cfg = {**config, 'genre_shrinkage': 1, 'genre_score_clip': [-1.0, 1.5], 'non_taste_genres': ['Free to Play']}
    preferences = spark.createDataFrame([
        ('u1', 'A', 100, ['Action'], 1.0),
        ('u1', 'B', 100, ['Action', 'RPG'], 0.15),
        ('u1', 'C', 50, ['RPG', 'Free to Play'], 0.7),
        ('u1', 'D', 0, ['Action'], 0.0),          # unplayed: ignored
        ('u1', 'E', 100, ['Free to Play'], 0.15), # no taste genre: ignored
        ('u2', 'F', 100, ['Action'], 0.15),
        ('u2', 'G', 100, ['Strategy'], 0.15),
    ], 'user_id string, item_id string, playtime_min long, genres array<string>, preference_weight double')
    rows = {(r.user_id, r.genre): r for r in users_step.user_genre_scores(preferences, cfg).collect()}
    assert set(rows) == {(u, g) for u in ['u1', 'u2'] for g in ['Action', 'RPG', 'Strategy']}
    u1_action = rows[('u1', 'Action')]
    assert u1_action.played_games == 2 and u1_action.exposure_weight == pytest.approx(1.5)
    assert rows[('u1', 'RPG')].exposure_weight == pytest.approx(1.5)   # half of B plus all of C
    # Population: Action 2.5 of 5 units, RPG 1.5, Strategy 1.
    assert u1_action.exposure_score == pytest.approx(math.log(((1.5 + 0.5) / 4) / 0.5))
    assert rows[('u1', 'RPG')].exposure_score == pytest.approx(math.log(((1.5 + 0.3) / 4) / 0.3))
    assert rows[('u1', 'Strategy')].exposure_score == -1.0             # never played: clipped
    action_rate = (1.075 + 0.15) / 2.5
    assert u1_action.satisfaction_score == pytest.approx(math.log(((1.075 + action_rate) / 2.5) / action_rate))
    assert u1_action.satisfaction_score > 0 > rows[('u2', 'Action')].satisfaction_score


def test_heldout_targets_cover_only_hidden_pairs(spark, config):
    cfg = {**config, 'min_user_played_games': 2, 'min_game_players': 2}
    enriched = spark.createDataFrame([('u', '1', 30, True, True), ('u', '2', 5, False, False), ('u', '3', 300, True, False)],
                                     'user_id string, item_id string, playtime_min long, can_recommend boolean, '
                                     'can_bundle boolean')
    users = spark.createDataFrame([('u', False)], USERS)
    reviews = spark.createDataFrame([('u', '1', True, False, True)], REVIEWS)
    assignments = spark.createDataFrame([('u', '1', 'validation'), ('u', '2', 'test'), ('u', '3', 'train')],
                                        'user_id string, item_id string, split string')
    popularity = spark.createDataFrame([('1', 'popular'), ('2', 'niche'), ('3', 'mid')],
                                       'item_id string, popularity_band string')
    result = {r.item_id: r for r in users_step.heldout_targets(enriched, users, reviews, assignments, popularity,
                                                                cfg).collect()}
    assert set(result) == {'1', '2'}
    assert result['1'].split == 'validation' and result['1'].strong_target and result['1'].preference_weight == 1.0
    assert result['2'].split == 'test' and not result['2'].strong_target and not result['2'].can_recommend
    assert result['1'].can_bundle and not result['2'].can_bundle
    assert result['1'].popularity_band == 'popular' and result['2'].popularity_band == 'niche'


def test_game_popularity_bands_and_anchors(spark, config):
    cfg = {**config, 'popularity_band_edges': [2, 3]}
    preferences = spark.createDataFrame(
        [(u, 'big', 10, 'like') for u in 'abc'] + [(u, 'free', 10, 'unknown') for u in 'abc']
        + [('a', 'mid', 10, 'inferred_like'), ('b', 'mid', 0, 'unknown'), ('c', 'mid', 5, 'unknown')]
        + [('a', 'small', 10, 'unknown'), ('b', 'small', None, 'unknown')],
        'user_id string, item_id string, playtime_min long, preference_label string')
    groups = spark.createDataFrame([
        ('big', 'Big', True, True, 9.99, False), ('free', 'Free', True, True, 0.0, True),
        ('mid', 'Mid', True, True, 4.99, False), ('small', 'Small', True, False, None, None),
        ('nobody', 'Nobody', True, True, 1.99, False),
    ], 'game_group_id string, name string, can_recommend boolean, can_bundle boolean, list_price double, '
       'is_free boolean')
    rows = {r.item_id: r for r in users_step.game_popularity(preferences, groups, cfg).collect()}
    assert {i: r.popularity_band for i, r in rows.items()} == {
        'big': 'popular', 'free': 'popular', 'mid': 'mid', 'small': 'niche', 'nobody': 'niche'}
    assert (rows['mid'].train_owners, rows['mid'].train_players, rows['mid'].train_likers) == (3, 2, 1)
    assert rows['nobody'].train_players == 0 and rows['small'].train_players == 1
    # Only a popular, priced, paid game can anchor a bundle.
    assert rows['big'].can_anchor and not rows['free'].can_anchor and not rows['mid'].can_anchor


def test_user_tiers_and_evaluation_groups(spark, config):
    cfg = {**config, 'user_tier_edges': [5, 20], 'eval_group_edges': [10, 20], 'min_split_played_games': 5}
    users = spark.createDataFrame([(u,) for u in ['empty', 'idle', 'cold', 'mid', 'warm']], 'user_id string')
    library = ([('idle', '1', 0)] + [('cold', str(i), 10) for i in range(3)] +
               [('mid', str(i), 10) for i in range(12)] + [('warm', str(i), 10) for i in range(25)])
    enriched = spark.createDataFrame(library, 'user_id string, item_id string, playtime_min long')
    hidden = {('mid', '0'), ('mid', '1'), ('warm', '0'), ('warm', '1')}
    train = enriched.filter(~(enriched.user_id.isin('mid', 'warm') & enriched.item_id.isin('0', '1')))
    assignments = spark.createDataFrame([(u, i, 'test' if i == '1' else 'validation') for u, i in hidden],
                                        'user_id string, item_id string, split string')
    rows = {r.user_id: r for r in users_step.user_tiers(users, enriched, train, assignments, cfg).collect()}
    assert {u: r.library_user_tier for u, r in rows.items()} == {
        'empty': 'no_games', 'idle': 'unplayed_library', 'cold': 'cold', 'mid': 'medium', 'warm': 'warm'}
    assert rows['mid'].train_played_games == 10 and rows['mid'].eval_group == '10-19'
    assert rows['warm'].eval_group == '20+' and rows['cold'].eval_group is None
    # Far from the edges, both tiers agree; test_train_tier_ignores_hidden_games covers an edge.
    assert rows['warm'].library_user_tier == 'warm' and rows['warm'].train_user_tier == 'warm'
    assert rows['mid'].library_user_tier == 'medium' and rows['mid'].train_user_tier == 'medium'
    assert rows['cold'].has_personal_percentile is False and rows['mid'].has_personal_percentile


def test_train_tier_ignores_hidden_games(spark, config):
    cfg = {**config, 'user_tier_edges': [5, 20], 'eval_group_edges': [10, 20], 'min_split_played_games': 5}
    users = spark.createDataFrame([('edge',)], 'user_id string')
    enriched = spark.createDataFrame([('edge', str(i), 10) for i in range(21)], 'user_id string, item_id string, playtime_min long')
    train = enriched.filter(~enriched.item_id.isin('0', '1'))
    assignments = spark.createDataFrame([('edge', '0', 'validation'), ('edge', '1', 'test')],
                                        'user_id string, item_id string, split string')
    row = users_step.user_tiers(users, enriched, train, assignments, cfg).first()
    assert row.library_user_tier == 'warm' and row.train_user_tier == 'medium' and row.eval_group == '10-19'
