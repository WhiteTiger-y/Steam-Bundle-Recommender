import importlib.util
import json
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


def test_percentile_ties_labels_and_missing_evidence(spark, config):
    cfg = {**config, 'min_user_played_games': 2, 'min_game_players': 2}
    train = spark.createDataFrame([
        ('a', '1', 10), ('a', '2', 100), ('a', '3', 0),
        ('b', '1', 10), ('b', '2', 20), ('b', '3', 0),
    ], 'user_id string, item_id string, playtime_min long')
    users = spark.createDataFrame([('a', False), ('b', False)], 'user_id string, identity_conflict boolean')
    signals = cleaning.engagement_signals(train, users, cfg)
    scores = {(r.user_id, r.item_id): r for r in signals.collect()}
    assert scores[('a', '1')].game_engagement_percentile == 0
    assert scores[('b', '1')].game_engagement_percentile == 0
    assert scores[('a', '2')].user_engagement_percentile == 1
    assert scores[('a', '2')].game_engagement_percentile == 1
    reviews = spark.createDataFrame([
        ('a', '1', True, False, True), ('b', '2', False, False, True),
    ], 'user_id string, item_id string, review_recommend boolean, review_conflict boolean, has_review boolean')
    result = {(r.user_id, r.item_id): r for r in cleaning.preference_labels(train, signals, reviews, cfg).collect()}
    assert result[('a', '1')].preference_label == 'like'
    assert result[('b', '2')].preference_label == 'not_like'
    assert result[('a', '2')].preference_label == 'inferred_like'
    assert result[('a', '3')].preference_label == 'unknown'
    assert result[('a', '3')].like_value is None
    assert len(result) == train.count()


def test_long_playtime_rule_boundaries_and_review_priority(spark, config):
    cfg = {**config, 'long_playtime_threshold_minutes': 120, 'engagement_percentile_cutoff': 0.6}
    cases = [
        # item, minutes, personal rank, game rank, label, source
        ('fallback_missing_game', 121, 0.61, None, 'inferred_like', 'long_playtime_personal_engagement'),
        ('fallback_low_game', 180, 0.8, 0.2, 'inferred_like', 'long_playtime_personal_engagement'),
        ('equal_time', 120, 0.8, None, 'unknown', 'insufficient_evidence'),
        ('equal_rank', 121, 0.6, None, 'unknown', 'insufficient_evidence'),
        ('missing_rank', 240, None, 0.9, 'unknown', 'insufficient_evidence'),
        ('short_but_both', 60, 0.6, 0.6, 'inferred_like', 'both_playtime_signals'),
        ('both_rules', 180, 0.8, 0.9, 'inferred_like', 'both_playtime_signals'),
        ('negative_vote', 180, 0.8, 0.9, 'not_like', 'explicit_review'),
        ('positive_vote', 180, 0.8, None, 'like', 'explicit_review'),
        ('conflict', 180, 0.8, None, 'unknown', 'unresolved_review_conflict'),
    ]
    train = spark.createDataFrame(
        [('u', item, minutes) for item, minutes, *_ in cases],
        'user_id string, item_id string, playtime_min long',
    )
    signals = spark.createDataFrame(
        [('u', item, personal, game) for item, _, personal, game, *_ in cases],
        'user_id string, item_id string, user_engagement_percentile double, game_engagement_percentile double',
    )
    reviews = spark.createDataFrame(
        [('u', 'negative_vote', False, False, True),
         ('u', 'positive_vote', True, False, True),
         ('u', 'conflict', None, True, True)],
        'user_id string, item_id string, review_recommend boolean, review_conflict boolean, has_review boolean',
    )
    actual = {r.item_id: (r.preference_label, r.label_source, r.like_value)
              for r in cleaning.preference_labels(train, signals, reviews, cfg).collect()}
    values = {'inferred_like': True, 'like': True, 'not_like': False, 'unknown': None}
    assert actual == {item: (label, source, values[label]) for item, _, _, _, label, source in cases}
