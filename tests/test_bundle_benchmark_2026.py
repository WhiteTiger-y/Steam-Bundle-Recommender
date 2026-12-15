"""Checks for aggregate reporting and the two 2026 comparison views."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.benchmarks import REPORT, VIEWS


def test_denominators_and_no_results():
    pytest.importorskip('pyspark')
    from extra_data.benchmark_bundles_2026 import Preferences, record, summary

    counts, seen = Counter(), set()
    prefs = Preferences(minimum=15, maximum=25)
    compat = SimpleNamespace(has_rule=lambda ids: {'a', 'c'} <= set(ids))
    rows = [dict(item_id=i, bundle_rank=1, bundle_price=20, model='Blend') for i in 'abc']
    genres = {'a': {'RPG'}, 'b': {'RPG'}, 'c': {'FPS'}}
    record(counts, seen, rows, {('Blend', 1): 'Explore'}, 'Blend', 'b', set(), genres, {'b'}, prefs, compat)
    record(counts, seen, [], {}, 'Blend', 'd', set(), genres, set(), prefs, compat)
    report = summary(counts, seen, 2, 1, 6, True)
    assert report['hit'] == .5 and report['eligible_hit'] == 1
    assert report['diversity'] == pytest.approx(2 / 3)
    assert report['discovery'] == pytest.approx(1 / 3)
    assert report['coverage'] == .5 and report['completion'] == 0
    assert report['co_play'] == 1 and report['genres_per_bundle'] == 2
    assert report['compliance'] == 1 and report['style_hits']['Explore'] == 1
    empty = summary(Counter(), set(), 1, 0, 3, True)
    assert empty['eligible_hit'] is None and empty['compliance'] is None and empty['hit'] == 0


def test_reports_violations():
    pytest.importorskip('pyspark')
    from extra_data.benchmark_bundles_2026 import Preferences, record

    counts = Counter()
    rows = [dict(item_id=i, bundle_rank=1, bundle_price=30, model='Blend') for i in 'abb']
    record(counts, set(), rows, {('Blend', 1): 'Budget'}, 'Blend', 'c', {'a'},
           {'a': {'Action'}, 'b': {'RPG'}}, set(), Preferences(maximum=25),
           SimpleNamespace(has_rule=lambda ids: False))
    assert counts['duplicates'] == counts['owned'] == 1
    assert counts['within'] == counts['hits'] == 0


def test_pilot_rejects_leakage(tmp_path, monkeypatch):
    pytest.importorskip('pyspark')
    import pandas as pd
    from extra_data import benchmark_bundles_2026 as bench

    monkeypatch.setattr(bench, 'candidate_tables', lambda *_: ({}, None))
    (tmp_path / 'pilot').mkdir()
    for file in ['pilot/ratings.parquet', 'targets.parquet']:
        pd.DataFrame({'user_id': ['overlap']}).to_parquet(tmp_path / file)
    with pytest.raises(ValueError, match='no overlap'):
        bench.pilot(tmp_path, {})


def test_frozen_report():
    report = json.loads(REPORT.read_text())
    n = report['individual']['accounts']
    assert n == 702
    for scenario, data in report['scenarios'].items():
        assert set(data['models']) == {'Popular', 'ALS + discovery', 'Blend'}
        for model in data['models'].values():
            assert model['hits'] == sum(model['style_hits'].values())
            assert model['hits'] <= data['eligible_targets'] <= n
            assert model['hit'] == pytest.approx(model['hits'] / n)
            assert model['coverage'] == pytest.approx(model['unique_games'] / report['paid_pool'])
            assert model['duplicate_rate'] == model['owned_violations'] == 0
            assert model['bundles'] <= 9 * n
            assert 0 < model['co_play'] < 1 and model['genres_per_bundle'] > 1
            if scenario == 'limited':
                assert model['compliance'] == 1
                assert 15 <= model['mean_price'] <= 25


def test_comparison_navigation(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv('STEAM_APP_DATA_DIR', raising=False)
    home = Path(__file__).resolve().parents[1] / 'app/Home.py'
    at = AppTest.from_file(str(home), default_timeout=30).switch_page('pages/4_Model_comparison.py').run()
    at.segmented_control[0].select(VIEWS[1]).run()
    assert not at.exception and len(at.dataframe[0].value) == 4
    assert len(at.get('vega_lite_chart')) == 2
    at.segmented_control[0].select(VIEWS[2]).run()
    assert not at.exception and len(at.dataframe[0].value) == 3
    assert 'Bundle hit rate' in at.dataframe[0].value
    at.radio[0].set_value(at.radio[0].options[1]).run()
    assert not at.exception and 'Within budget' in at.dataframe[-1].value
    at.segmented_control[0].select(VIEWS[0]).run()
    assert not at.exception and at.radio[0].label == 'Split'
