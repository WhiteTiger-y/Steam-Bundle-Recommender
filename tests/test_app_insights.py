"""Insights: the optional tables, their export, and the page with and without them."""
import json
import shutil

import pandas as pd
import pytest

from app import contract, export, settings
from app.data import PLAYER_KEY
from app.insights import duration, group_name, pattern_table, runtime_table
from test_app_export import LIBRARIES, RAW_NAMES, anon, make_run, read, run_export
from tools import time_stages

HOME = str(settings.ROOT / 'app' / 'Home.py')


def add_sources(run, items):
    """Files as models/09, models/bundle_rules and tools/time_stages.py write them."""
    folder = run / 'models' / 'segments'
    folder.mkdir(parents=True)
    names = {'S1': 'Big library, RPG fans', 'S2': 'Small library', 'EMPTY': 'Empty library'}
    users = list(LIBRARIES)
    pd.DataFrame({'user_id': users, 'segment': [list(names)[i % 3] for i in range(len(users))]}).assign(
        segment_name=lambda d: d['segment'].map(names)).to_parquet(folder / 'players.parquet', index=False)
    pd.DataFrame({'cluster': [0, 1], 'segment_name': ['Big library, RPG fans', 'Small library'], 'players': [3.0, 2.0],
                  'library_games': [80.0, 4.0], 'hours': [900.0, 20.0], 'backlog_share': [0.4, 0.1],
                  'top_game_share': [0.2, 0.9], 'genre_RPG': [0.6, 0.1], 'genre_Free_to_Play': [0.1, 0.4],
                  'segment': ['S1', 'S2']}).set_index('cluster').to_csv(folder / 'profiles.csv')
    rules = run / 'models' / 'bundle_rules'
    rules.mkdir()
    a, b, c = items
    pd.DataFrame({'antecedent_item_id': [a, b, a], 'consequent_item_id': [b, a, c], 'support': [0.1, 0.1, 0.01],
                  'confidence': [0.5, 0.8, 0.2], 'lift': [3.0, 3.0, 9.0]}).to_parquet(rules / 'part-0.parquet')
    common = {'mode': 'full', 'spark_master': 'local[4]', 'driver_memory': '4g', 'machine': 'Test, 8 cores',
              'run_id': 'timed-run', 'finished_at': '2026-12-12T00:00:00Z'}
    time_stages.record(run, 'models/01_als', 130.04, {**common, 'note': None})
    time_stages.record(run, 'cleaning/01_load_sources', 60, {**common, 'note': 'left out something'})


@pytest.fixture
def exported(tmp_path):
    run = make_run(tmp_path / 'runs')
    plain = tmp_path / 'plain'
    run_export(run, plain, players_per_tier=None)
    add_sources(run, read(plain, 'games')['item_id'].head(3).tolist())
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=None)
    return run, plain, out


def test_optional_tables_are_exported_and_valid(exported):
    run, plain, out = exported
    assert 'segments' not in contract.validate_folder(plain)            # an export without them stays valid
    assert not any(contract.validate_folder(plain).values())
    result = contract.validate_folder(out)
    assert set(contract.OPTIONAL_TABLES) < set(result) and not any(result.values())
    segments = read(out, 'segments').set_index('segment')
    assert segments['players'].sum() == len(LIBRARIES)
    assert list(segments.loc['S1', 'top_genres']) == ['RPG'] and list(segments.loc['S2', 'top_genres']) == ['Free to Play']
    assert pd.isna(segments.loc['EMPTY', 'hours'])
    text = read(out, 'player_segments').to_string()
    assert not [raw for raw in RAW_NAMES if raw in text]
    first = next(iter(LIBRARIES))
    assert group_name(read(out, 'player_segments'), read(out, 'segments'), anon(first)) == 'Big library, RPG fans'
    assert group_name(None, None, anon(first)) is None


def test_exporting_again_removes_optional_tables_the_run_lost(exported):
    run, _, out = exported
    shutil.rmtree(run / 'models' / 'segments')
    run_export(run, out, players_per_tier=None, overwrite=True)
    assert not (out / 'segments.parquet').exists() and (out / 'co_play_rules.parquet').exists()


def test_rules_with_unknown_games_fail_the_contract(exported):
    _, _, out = exported
    rules = read(out, 'co_play_rules').assign(consequent_item_id=['x', 'y', 'z'])
    export.pq.write_table(export.to_arrow('co_play_rules', rules), out / 'co_play_rules.parquet')
    assert 'not in games' in contract.validate_folder(out)['cross-table'][0]


def test_patterns_show_each_pair_once_strongest_first(exported):
    _, _, out = exported
    rules, games = read(out, 'co_play_rules'), read(out, 'games')
    a, b = rules.loc[rules['confidence'] == 0.5, ['antecedent_item_id', 'consequent_item_id']].iloc[0]
    table = pattern_table(rules, games)
    assert table['Times as likely'].tolist() == [9.0, 3.0] and table['Share who do'].tolist() == [0.2, 0.8]
    assert pattern_table(rules, games, min_support=0.05)['Times as likely'].tolist() == [3.0]
    assert pattern_table(rules, games, game=b)['Share who do'].tolist() == [0.8]
    assert pattern_table(rules, games, game='nothing').empty


def test_runtimes_keep_pipeline_order(exported):
    run, _, out = exported
    table = runtime_table(read(out, 'stage_runtimes'))
    assert table['Stage'].tolist() == ['Load raw files', 'Train and compare ALS']
    assert table['Time'].tolist() == ['1m 00s', '2m 10s'] and duration(42.4) == '42s'
    time_stages.record(run, 'models/01_als', 10, {'mode': 'full'})      # timing again replaces the entry
    saved = json.loads((run / 'reports' / time_stages.FILE).read_text())['stages']
    assert [s['seconds'] for s in saved] == [60, 10]


def page(monkeypatch, folder, name, player=None):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv(settings.DATA_DIR_ENV, str(folder))
    at = AppTest.from_file(HOME, default_timeout=60)
    if player:
        at.session_state[PLAYER_KEY] = player
    at.switch_page(f'pages/{name}').run()
    assert not at.exception and not at.error
    return at


def test_page_shows_the_tables(exported, monkeypatch):
    _, _, out = exported
    at = page(monkeypatch, out, '7_Insights.py')
    assert len(at.dataframe) == 3 and not at.info
    assert at.metric[0].value == '3m 10s'
    assert any('left out something' in c.value for c in at.caption)
    assert any('Player group' in c.value for c in page(monkeypatch, out, '1_Library.py', anon('mid_gamer')).caption)


def test_page_says_what_is_missing(monkeypatch):
    at = page(monkeypatch, settings.MOCK_DATA_DIR, '7_Insights.py')
    assert len(at.info) == 3 and not at.dataframe
