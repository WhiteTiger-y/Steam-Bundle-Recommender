import importlib.util
import json
import math
from pathlib import Path

import pytest
from pyspark.sql import functions as F

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('cleaning', ROOT / 'notebooks/01_v1_data_cleaning.py')
cleaning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cleaning)


@pytest.fixture(scope='session')
def config():
    return cleaning.load_config(ROOT)


@pytest.fixture(scope='session')
def spark(config):
    session = cleaning.start_spark(config)
    yield session
    session.stop()


def test_source_values_and_dates(config):
    assert cleaning.parse_record("{u'user_id': 'MiXeD', 'recommend': False}", config)['recommend'] is False
    assert cleaning.normalized_id(' MiXeD ') == 'MiXeD'
    assert cleaning.game_id(None) is None
    assert cleaning.game_id('620') == '620'
    assert cleaning.minutes_value(0) == (0, 'valid')
    for value in [-1, True, '12', 1.5, float('nan')]:
        assert cleaning.minutes_value(value) == (None, 'invalid')
    assert cleaning.minutes_value(None) == (None, 'missing')
    assert cleaning.full_review_date('Posted February 3.') is None
    assert cleaning.full_review_date('Posted February 3, 2015.') == '2015-02-03'
    with pytest.raises((ValueError, SyntaxError)):
        cleaning.parse_record("__import__('os').getcwd()", config)
    with pytest.raises(ValueError):
        cleaning.parse_record('{"x": [1, 2, 3]}', {**config, 'max_ast_nodes': 2})


def test_stream_quarantines_and_continues(tmp_path, config):
    source = tmp_path / 'source.json'
    source.write_bytes(b'x'*101+b'\n'+b'{"user_id":"ok"}\n'+b'broken\n')
    rejected, stats = [], {}
    rows = list(cleaning.source_records(source, {**config, 'max_line_bytes': 100},
                lambda *args: rejected.append(args), stats))
    assert [r[1]['user_id'] for r in rows] == ['ok']
    assert stats['oversized_lines'] == 1
    assert stats['parse_failures'] == 1
    assert len(rejected) == 2


def test_duplicate_minutes_and_unknowns(spark, config):
    schema = 'user_id string, item_id string, item_name string, playtime_min long, recent_min long, playtime_status string'
    source = spark.createDataFrame([
        ('u', '1', 'A', 10, 0, 'valid'), ('u', '1', 'A', 10, 0, 'valid'),
        ('u', '2', 'B', 10, 0, 'valid'), ('u', '2', 'B', 20, 0, 'valid'),
        ('u', '3', 'C', 0, 0, 'valid'), ('u', '4', 'D', None, None, 'invalid'),
    ], schema)
    result = {r.item_id: r for r in cleaning.clean_interactions(source, config).collect()}
    assert result['1'].playtime_min == 10
    assert result['1'].source_record_count == 2
    assert result['2'].playtime_min is None and result['2'].playtime_conflict
    assert result['3'].play_status == 'unplayed'
    assert result['4'].play_status == 'unknown'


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
    result = {r.item_id: r for r in cleaning.clean_reviews(source).collect()}
    assert result['1'].review_recommend is False and not result['1'].review_conflict
    assert result['2'].review_conflict and result['2'].review_recommend is None
    assert result['3'].review_conflict
    assert result['4'].review_recommend is None


def test_split_determinism_and_minimum(spark, config):
    interactions = spark.createDataFrame([('u', str(i), i) for i in range(7)]+[('sparse', '9', 4)],
                                         'user_id string, item_id string, playtime_min long')
    users = spark.createDataFrame([('u', False), ('sparse', False)], 'user_id string, identity_conflict boolean')
    first = cleaning.make_split(interactions, users, config)
    second = cleaning.make_split(interactions.repartition(2), users, config)
    assert first.exceptAll(second).count() == 0
    values = {(r.user_id, r.item_id): r.split for r in first.collect()}
    assert values[('u', '0')] == 'train'
    assert values[('sparse', '9')] == 'train'
    assert sum(x == 'validation' for x in values.values()) == 1
    assert sum(x == 'test' for x in values.values()) == 1


USERS = 'user_id string, identity_conflict boolean'
REVIEWS = 'user_id string, item_id string, review_recommend boolean, review_conflict boolean, has_review boolean'


def test_config_requires_every_preference_weight(tmp_path, config):
    broken = {**config, 'preference_weights': {'explicit_like': 1.0}}
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config/local.example.json').write_text(json.dumps(broken))
    with pytest.raises(ValueError, match='preference_weights'):
        cleaning.load_config(tmp_path)


def test_percentile_ties_labels_and_weights(spark, config):
    cfg = {**config, 'min_user_played_games': 2, 'min_game_players': 2,
           'user_percentile_shrinkage': 0, 'game_typical_shrinkage': 0}
    train = spark.createDataFrame([
        ('a', '1', 10), ('a', '2', 100), ('a', '3', 0),
        ('b', '1', 10), ('b', '2', 20), ('b', '3', 0),
    ], 'user_id string, item_id string, playtime_min long')
    users = spark.createDataFrame([('a', False), ('b', False)], USERS)
    signals = cleaning.engagement_signals(train, users, cfg)
    scores = {(r.user_id, r.item_id): r for r in signals.collect()}
    assert scores[('a', '1')].game_engagement_percentile == 0
    assert scores[('b', '1')].game_engagement_percentile == 0
    assert scores[('a', '2')].user_relative_percentile == 1
    assert scores[('a', '2')].game_engagement_percentile == 1
    reviews = spark.createDataFrame([('a', '1', True, False, True), ('b', '2', False, False, True)], REVIEWS)
    result = {(r.user_id, r.item_id): r for r in cleaning.preference_labels(train, signals, reviews, cfg).collect()}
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
    scores = {r.item_id: r for r in cleaning.engagement_signals(train, users, cfg).filter("user_id = 'u'").collect()}
    assert scores['short'].user_relative_percentile == 1 and scores['long'].user_relative_percentile == 0
    assert scores['short'].user_engagement_percentile == 0   # the old raw-time rank preferred the long game
    assert scores['short'].relative_engagement == pytest.approx(math.log(121) - math.log(61))


def test_user_percentile_shrinks_toward_the_middle(spark, config):
    cfg = {**config, 'min_user_played_games': 2, 'min_game_players': 1,
           'user_percentile_shrinkage': 2, 'game_typical_shrinkage': 0}
    train = spark.createDataFrame([('u', '1', 10), ('u', '2', 100)], 'user_id string, item_id string, playtime_min long')
    users = spark.createDataFrame([('u', False)], USERS)
    scores = {r.item_id: r.user_relative_percentile for r in cleaning.engagement_signals(train, users, cfg).collect()}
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
              for r in cleaning.preference_labels(train, signals, reviews, cfg).collect()}
    weight = lambda source: weights['played_low_evidence'] if source == 'unresolved_review_conflict' else weights[source]
    assert actual == {item: (label, source, weight(source)) for item, _, _, _, label, source in cases}


def test_genre_scores_split_units_and_separate_exposure_from_satisfaction(spark, config):
    cfg = {**config, 'genre_shrinkage': 1, 'genre_score_clip': [-1.0, 1.5], 'non_taste_genres': ['Free to Play']}
    preferences = spark.createDataFrame([
        ('u1', 'A', 100, True, ['Action'], 1.0),
        ('u1', 'B', 100, True, ['Action', 'RPG'], 0.15),
        ('u1', 'C', 50, True, ['RPG', 'Free to Play'], 0.7),
        ('u1', 'D', 0, True, ['Action'], 0.0),          # unplayed: ignored
        ('u1', 'E', 100, False, ['Utilities'], 0.15),   # not eligible: ignored
        ('u2', 'F', 100, True, ['Action'], 0.15),
        ('u2', 'G', 100, True, ['Strategy'], 0.15),
    ], 'user_id string, item_id string, playtime_min long, recommendation_eligible boolean, '
       'genres array<string>, preference_weight double')
    rows = {(r.user_id, r.genre): r for r in cleaning.user_genre_scores(preferences, cfg).collect()}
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
    enriched = spark.createDataFrame([('u', '1', 30), ('u', '2', 5), ('u', '3', 300)],
                                     'user_id string, item_id string, playtime_min long')
    users = spark.createDataFrame([('u', False)], USERS)
    reviews = spark.createDataFrame([('u', '1', True, False, True)], REVIEWS)
    assignments = spark.createDataFrame([('u', '1', 'validation'), ('u', '2', 'test'), ('u', '3', 'train')],
                                        'user_id string, item_id string, split string')
    result = {r.item_id: r for r in cleaning.heldout_targets(enriched, users, reviews, assignments, cfg).collect()}
    assert set(result) == {'1', '2'}
    assert result['1'].split == 'validation' and result['1'].strong_target and result['1'].preference_weight == 1.0
    assert result['2'].split == 'test' and not result['2'].strong_target
