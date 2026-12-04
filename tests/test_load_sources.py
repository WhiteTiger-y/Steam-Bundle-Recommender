import json

import pytest

from cleaning import common
from conftest import ROOT, load_notebook_module

load = load_notebook_module('cleaning/01_load_sources.py', 'load_sources')


def test_source_values_and_dates(config):
    assert common.parse_record("{u'user_id': 'MiXeD', 'recommend': False}", config)['recommend'] is False
    assert common.normalized_id(' MiXeD ') == 'MiXeD'
    assert common.game_id(None) is None
    assert common.game_id('620') == '620'
    assert common.minutes_value(0) == (0, 'valid')
    for value in [-1, True, '12', 1.5, float('nan')]:
        assert common.minutes_value(value) == (None, 'invalid')
    assert common.minutes_value(None) == (None, 'missing')
    assert common.full_review_date('Posted February 3.') is None
    assert common.full_review_date('Posted February 3, 2015.') == '2015-02-03'
    with pytest.raises((ValueError, SyntaxError)):
        common.parse_record("__import__('os').getcwd()", config)
    with pytest.raises(ValueError):
        common.parse_record('{"x": [1, 2, 3]}', {**config, 'max_ast_nodes': 2})


def test_store_text_is_unescaped():
    assert common.normalized_strings(['Design &amp; Illustration', ' Action ', 'Action', '']) == \
        ['Action', 'Design & Illustration']
    assert common.store_text('Sam &amp; Max') == 'Sam & Max'


def test_release_dates_take_the_latest_possible_day():
    assert common.release_date_value('2016-08-31') == ('2016-08-31', 'day')
    assert common.release_date_value('Jun 2009') == ('2009-06-30', 'month')
    assert common.release_date_value('Feb 2016') == ('2016-02-29', 'month')
    assert common.release_date_value('2017') == ('2017-12-31', 'year')
    assert common.release_date_value('Coming Soon') == (None, None)
    assert common.release_date_value('Q2 2017') == (None, None)
    assert common.release_date_value(None) == (None, None)


def test_text_prices_mark_free_items():
    assert load.store_price(4.99) == (4.99, False)
    assert load.store_price(0) == (0.0, True)
    assert load.store_price('Free to Play') == (None, True)
    assert load.store_price('Free Mod') == (None, True)
    assert load.store_price('Starting at $499.00') == (None, None)
    assert load.store_price(float('nan')) == (None, None)


def test_stream_quarantines_and_continues(tmp_path, config):
    source = tmp_path / 'source.json'
    source.write_bytes(b'x'*101+b'\n'+b'{"user_id":"ok"}\n'+b'broken\n')
    rejected, stats = [], {}
    rows = list(common.source_records(source, {**config, 'max_line_bytes': 100},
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
    result = {r.item_id: r for r in load.clean_interactions(source, config).collect()}
    assert result['1'].playtime_min == 10
    assert result['1'].source_record_count == 2
    assert result['2'].playtime_min is None and result['2'].playtime_conflict
    assert result['3'].play_status == 'unplayed'
    assert result['4'].play_status == 'unknown'


def test_config_requires_every_preference_weight(tmp_path, config):
    broken = {**config, 'preference_weights': {'explicit_like': 1.0}}
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config/local.example.json').write_text(json.dumps(broken))
    with pytest.raises(ValueError, match='preference_weights'):
        common.load_config(tmp_path)


def test_runs_continue_the_newest_finished_step(tmp_path, config):
    cfg = {**config, 'output_dir': str(tmp_path), 'run_id': None}
    for run in ['20260101T000000Z_a', '20260102T000000Z_b', '20260103T000000Z_c']:
        (tmp_path / run).mkdir()
    for run in ['20260101T000000Z_a', '20260102T000000Z_b']:
        common.write_report(tmp_path / run, '01_load_sources', {})
    assert common.find_run(cfg, '01_load_sources')[0] == '20260102T000000Z_b'
    with pytest.raises(FileNotFoundError):
        common.find_run(cfg, '02_game_cleaning')
    run = tmp_path / '20260102T000000Z_b'
    (run / 'features').mkdir()
    common.write_report(run, '03_user_cleaning', {})
    common.prepare_step(run, '02_game_cleaning')
    assert (run / 'games').is_dir() and not (run / 'features').exists()
    assert not (run / 'reports/03_user_cleaning.json').exists()
    assert (run / 'reports/01_load_sources.json').exists()
