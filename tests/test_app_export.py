"""The export job (app/export.py) on a tiny fake run folder written with pandas in the pipeline's layout.

No Spark: every table is a folder of part files with Spark's _SUCCESS and .crc
files next to them, as cleaning/03 writes it.
"""
import json
import uuid

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app import contract, export, settings

SALT = 'test-salt'
SETTINGS = {'mode': 'sample', 'user_tier_edges': [3, 6], 'eval_group_edges': [3, 5], 'popularity_band_edges': [2, 4],
            'min_split_played_games': 3, 'genre_score_clip': [-1.0, 1.5], 'split_seed': 42}
RUN_ID = '20261206T101500Z_ab12cd34'
GROUPS = ('1-2', '3-4', '5+')  # eval_group_labels(3, 3, 5)

# game -> (name, genres, price, is_free, can_recommend); 70 has no known price, 80 is outside the snapshot window
GAMES = {
    '10': ('Iron Harbor', ['Action'], 9.99, False, True),
    '20': ('Quiet Garden', ['Indie', 'Casual'], 4.99, False, True),
    '30': ('Neon Circuit', ['Racing'], 19.99, False, True),
    '40': ('Lost Archive', ['Adventure', 'Indie'], 14.99, False, True),
    '50': ('Paper Colony', ['Strategy'], 0.99, False, True),
    '60': ('Wild Summit', ['Action', 'Free to Play'], 0.0, True, True),
    '70': ('Hollow Tide', ['RPG'], None, None, True),
    '80': ('Future Engine', ['Simulation'], 29.99, False, False),
}
# raw Steam username -> [(game, minutes)]; the first two played games of a split player are hidden
LIBRARIES = {
    'empty_owner': [],
    'idle_buyer': [('10', 0), ('20', 0)],
    'cold_kid': [('10', 30), ('30', 0)],
    'mid_gamer': [('10', 200), ('20', 50), ('30', 700), ('40', None), ('50', 0)],
    'js41637': [('10', 900), ('20', 120), ('30', 40), ('40', 600), ('50', 10), ('60', 300), ('70', 0), ('80', 5)],
    '76561198000000001': [('10', 15), ('20', 800), ('40', 60), ('60', 2000), ('70', 90), ('30', 0)],
}
RAW_NAMES = list(LIBRARIES)


# --- the fake run ------------------------------------------------------------------

def write_spark_folder(path, frame):
    """A Spark-style output folder: two part files, _SUCCESS and .crc files."""
    path.mkdir(parents=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    half = table.num_rows // 2
    for i, part in enumerate([table.slice(0, half), table.slice(half)]):
        name = f'part-{i:05d}-{uuid.uuid4()}-c000.snappy.parquet'
        pq.write_table(part, path / name)
        (path / f'.{name}.crc').write_bytes(b'crc')
    (path / '_SUCCESS').write_bytes(b'')


def label(minutes):
    if not minutes:
        return 'unknown'
    return 'like' if minutes > 500 else ('inferred_like' if minutes > 100 else 'unknown')


def eval_group(train_played):
    return GROUPS[0] if train_played < 3 else (GROUPS[1] if train_played < 5 else GROUPS[2])


def tier(owned, played):
    return ('no_games' if owned == 0 else 'unplayed_library' if played == 0 else 'cold' if played < 3
            else 'medium' if played < 6 else 'warm')


def hidden_pairs():
    """Two hidden games (validation, test) per player with at least 3 played games."""
    pairs = set()
    for user, games in LIBRARIES.items():
        played = [item for item, minutes in games if minutes]
        if len(played) >= SETTINGS['min_split_played_games']:
            pairs |= {(user, item) for item in played[:2]}
    return pairs


def make_run(base, evaluation=True):
    run = base / RUN_ID
    hidden = hidden_pairs()
    full = pd.DataFrame([
        {'user_id': u, 'item_id': i, 'playtime_min': m, 'name': GAMES[i][0], 'genres': GAMES[i][1],
         'play_status': 'unknown' if m is None else ('unplayed' if m == 0 else 'played'), 'recent_min': 0}
        for u, games in LIBRARIES.items() for i, m in games]).astype({'playtime_min': 'Int64'})
    train = full[[(u, i) not in hidden for u, i in zip(full['user_id'], full['item_id'])]].copy()
    train['preference_label'] = train['playtime_min'].map(lambda m: label(None if pd.isna(m) else m))
    train['review_recommend'] = None  # review fields exist in the pipeline table; the export must not copy them
    write_spark_folder(run / 'features/game_interactions_full', full)
    write_spark_folder(run / 'features/preference_signals', train)

    rows = []
    for user, games in LIBRARIES.items():
        played = sum(bool(m) for _, m in games)
        train_played = sum(bool(m) for i, m in games if (user, i) not in hidden)
        in_split = any((user, i) in hidden for i, _ in games)
        rows.append({'user_id': user, 'library_owned_games': len(games), 'library_played_games': played,
                     'train_owned_games': len(games) - (2 if in_split else 0), 'train_played_games': train_played,
                     'library_user_tier': tier(len(games), played), 'train_user_tier': tier(len(games), train_played),
                     'eval_group': eval_group(train_played) if in_split else None, 'in_evaluation': in_split})
    write_spark_folder(run / 'features/user_tiers', pd.DataFrame(rows))

    genre_rows = []
    for user in train.loc[train['play_status'] == 'played', 'user_id'].unique():
        mine = train[(train['user_id'] == user) & (train['play_status'] == 'played')]
        for n, genre in enumerate(['Action', 'Indie']):
            count = sum(genre in GAMES[i][1] for i in mine['item_id'])
            genre_rows.append({'user_id': user, 'genre': genre, 'played_games': count, 'exposure_weight': 1.0,
                               'exposure_score': 0.2 * count - 0.3,
                               'satisfaction_score': None if n else 0.1 * count, 'data_scope': 'train_only'})
    write_spark_folder(run / 'features/user_genre_scores', pd.DataFrame(genre_rows))

    groups = pd.DataFrame([
        {'game_group_id': i, 'name': name, 'genres_clean': genres, 'tags': genres + ['Singleplayer'],
         'list_price': price, 'can_price': price is not None, 'is_free': free, 'can_recommend': rec,
         'can_bundle': rec and price is not None, 'member_names': [name], 'developer': 'Studio'}
        for i, (name, genres, price, free, rec) in GAMES.items()])
    write_spark_folder(run / 'games/game_groups', groups)
    players = train[train['play_status'] == 'played'].groupby('item_id').size()
    popularity = groups[['game_group_id', 'list_price', 'can_bundle']].rename(columns={'game_group_id': 'item_id'})
    popularity['train_players'] = popularity['item_id'].map(players).fillna(0).astype('int64')
    popularity['popularity_band'] = contract.popularity_bands(popularity['train_players'], 2, 4)
    popularity['can_anchor'] = ((popularity['popularity_band'] == 'popular') & popularity['can_bundle']
                                & (popularity['list_price'].fillna(0) > 0))
    write_spark_folder(run / 'features/game_popularity', popularity)

    (run / 'reports').mkdir()
    (run / 'reports/03_user_cleaning.json').write_text(json.dumps(
        {'run_id': RUN_ID, 'step': '03_user_cleaning', 'mode': 'sample', 'parameters': SETTINGS}), encoding='utf-8')
    if evaluation:
        (run / 'evaluation').mkdir()
        write_result(run / 'evaluation/global_popularity__validation.json', reportable=True)
        write_result(run / 'evaluation/old_model__validation.json', reportable=False)
    return run


def write_result(path, reportable):
    """A harness result (evaluation/harness.py evaluate) for two groups, two answer sets and K 5, 10."""
    metric = lambda players, answer_set, n, hit: {
        'model': 'global_popularity', 'split': 'validation', 'players': players, 'answer_set': answer_set,
        'answers': n, 'hit@5': hit if n else None, 'ndcg@5': hit / 2 if n else None,
        'hit@10': min(1.0, 2 * hit) if n else None, 'ndcg@10': hit if n else None}
    beyond = {'catalog_coverage': 0.5, 'popular_share': 0.5, 'mid_share': 0.25, 'little_known_share': 0.25,
              'novelty_bits': 1.5}
    result = {'model': path.stem.split('__')[0], 'split': 'validation', 'ks': [5, 10], 'players': 2,
              'split_on_merged_ids': reportable,
              'metrics': [metric('all players', 'all', 2, 0.5), metric('all players', 'less_popular', 0, None),
                          metric(GROUPS[1], 'bundle', 1, 0.0), metric(None, 'all', 1, 0.0)],
              'beyond_accuracy': {'@5': beyond, '@10': {**beyond, 'catalog_coverage': 0.75}}}
    path.write_text(json.dumps(result), encoding='utf-8')


@pytest.fixture
def run(tmp_path):
    return make_run(tmp_path / 'runs')


def run_export(run, out, **kwargs):
    return export.export_run(run, out, salt=SALT, exported_at='2026-12-06T12:00:00Z', **kwargs)


def read(out, name):
    return contract.read_table(out, name)


# --- the export ------------------------------------------------------------------------

def test_export_passes_the_contract(run, tmp_path):
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    assert contract.validate_folder(out) == {name: [] for name in [*contract.TABLES, 'cross-table']}
    assert summary['rows']['player_profile'] == len(LIBRARIES)
    assert summary['rows']['player_library'] == sum(map(len, LIBRARIES.values()))
    assert summary['rows']['recommendations'] == summary['rows']['bundles'] == 0
    assert summary['rows']['games'] == len(GAMES)


def test_player_ids_are_salted_hashes_and_no_username_leaks(run, tmp_path):
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=None)
    expected = sorted(contract.anonymize_user_id(name, SALT) for name in RAW_NAMES)
    assert sorted(read(out, 'player_profile')['user_id']) == expected
    for name in contract.TABLES:
        text = read(out, name).astype(str).to_string()
        assert not [raw for raw in RAW_NAMES if raw in text], name


def test_profile_and_library_follow_the_run(run, tmp_path):
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=None)
    profile = read(out, 'player_profile').set_index('user_id')
    library = read(out, 'player_library')
    mid = contract.anonymize_user_id('mid_gamer', SALT)
    assert profile.loc[mid, ['user_tier', 'library_owned_games', 'library_played_games', 'library_unplayed_games']
                       ].tolist() == ['medium', 5, 3, 1]
    assert profile.loc[mid, 'backlog_share'] == pytest.approx(1 / 5)
    assert profile.loc[mid, 'eval_group'] == GROUPS[0]
    empty = contract.anonymize_user_id('empty_owner', SALT)
    assert profile.loc[empty, 'user_tier'] == 'no_games' and pd.isna(profile.loc[empty, 'backlog_share'])
    mine = library[library['user_id'] == mid].set_index('item_id')
    assert mine['preference_label'][['10', '20']].isna().all()        # hidden validation and test games
    assert mine.loc['30', 'preference_label'] == 'like'
    assert mine.loc['40', 'play_status'] == 'unknown' and pd.isna(mine.loc['40', 'playtime_min'])


def test_games_carry_the_bundle_columns(run, tmp_path):
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=None)
    games = read(out, 'games').set_index('item_id')
    assert not games.loc['70', 'can_bundle'] and not games.loc['80', 'can_bundle'] and games.loc['10', 'can_bundle']
    assert games.loc['60', 'is_free'] and not games.loc['60', 'can_anchor']  # free games never anchor
    assert set(games['popularity_band']) <= set(contract.POPULARITY_BANDS)
    assert list(games.loc['20', 'genres_clean']) == ['Indie', 'Casual']


def test_metrics_come_from_reportable_results(run, tmp_path):
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    metrics = read(out, 'metrics')
    assert set(metrics['model']) == {'global_popularity'}                 # old_model is not reportable
    assert len(metrics) == 3 * 2                                           # 3 rows with a group, K 5 and 10
    assert set(metrics['run_id']) == {RUN_ID} and set(metrics['params']) == {'{}'}
    row = metrics[(metrics['eval_group'] == 'all players') & (metrics['answer_set'] == 'all') & (metrics['k'] == 10)]
    assert row[['hit_rate', 'ndcg', 'catalog_coverage']].iloc[0].tolist() == [1.0, 0.5, 0.75]
    assert metrics.loc[metrics['answers'] == 0, 'hit_rate'].isna().all()
    assert any('old_model__validation.json' in note for note in summary['notes'])
    assert any('without an evaluation group' in note for note in summary['notes'])


def test_run_without_evaluation_gets_empty_metrics(tmp_path):
    run = make_run(tmp_path / 'runs', evaluation=False)
    summary = run_export(run, tmp_path / 'export')
    assert summary['rows']['metrics'] == 0
    assert any('metrics is empty' in note for note in summary['notes'])


def test_run_settings_record_the_run(run, tmp_path):
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=1)
    settings_row = contract.run_settings(read(out, 'run_settings'))
    assert settings_row == contract.RunSettings(
        run_id=RUN_ID, mode='sample', tier_edges=(3, 6), min_split_played_games=3, eval_group_edges=(3, 5),
        popularity_band_edges=(2, 4), demo_players_per_tier=1, exported_at='2026-12-06T12:00:00Z')
    assert settings_row.eval_groups == GROUPS


def test_demo_sample_limits_every_player_table(run, tmp_path):
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=1)
    profile = read(out, 'player_profile')
    assert profile['user_tier'].value_counts().to_dict() == {t: 1 for t in contract.USER_TIERS}
    for name in ['player_library', 'player_genres']:
        assert set(read(out, name)['user_id']) <= set(profile['user_id'])
    assert contract.run_settings(read(out, 'run_settings')).demo_players_per_tier == 1


def test_demo_sample_is_the_same_for_the_same_seed(run, tmp_path):
    first = run_export(run, tmp_path / 'a', players_per_tier=1, seed=7)
    second = run_export(run, tmp_path / 'b', players_per_tier=1, seed=7)
    assert first['rows'] == second['rows']
    pd.testing.assert_frame_equal(read(tmp_path / 'a', 'player_profile'), read(tmp_path / 'b', 'player_profile'))


# --- refusing bad input ----------------------------------------------------------------

def test_an_unfinished_run_is_refused(run, tmp_path):
    (run / 'reports/03_user_cleaning.json').unlink()
    with pytest.raises(export.ExportError, match='not a finished run.*03_user_cleaning.json'):
        run_export(run, tmp_path / 'export')


def test_a_changed_pipeline_table_is_refused(run, tmp_path):
    folder = run / 'features/game_popularity'
    for part in folder.glob('part-*.parquet'):
        pq.write_table(pq.read_table(part).drop_columns(['can_anchor']), part)
    with pytest.raises(export.ExportError, match=r"features/game_popularity has no columns \['can_anchor'\]"):
        run_export(run, tmp_path / 'export')


def test_another_genre_clip_is_refused(run, tmp_path):
    report = run / 'reports/03_user_cleaning.json'
    data = json.loads(report.read_text(encoding='utf-8'))
    data['parameters']['genre_score_clip'] = [-2.0, 2.0]
    report.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(export.ExportError, match='GENRE_SCORE_RANGE'):
        run_export(run, tmp_path / 'export')


def test_output_folder_rules(run, tmp_path):
    out = tmp_path / 'export'
    run_export(run, out)
    with pytest.raises(export.ExportError, match='--overwrite'):
        run_export(run, out)
    run_export(run, out, overwrite=True)
    (out / 'notes.txt').write_text('mine')
    with pytest.raises(export.ExportError, match='not app tables'):
        run_export(run, out, overwrite=True)
    with pytest.raises(export.ExportError, match='outside the run folder'):
        run_export(run, run / 'app_export')
    with pytest.raises(export.ExportError, match='mock_data'):
        run_export(run, settings.MOCK_DATA_DIR, overwrite=True)


def test_nothing_is_written_when_the_contract_fails(run, tmp_path, monkeypatch):
    real = export.read_source

    def drop_a_game(run_dir, name, users=None):  # players then own a game that is not in games
        frame = real(run_dir, name, users)
        return frame[frame['game_group_id'] != '10'] if name == 'games/game_groups' else frame
    monkeypatch.setattr(export, 'read_source', drop_a_game)
    with pytest.raises(ValueError, match='nothing was written(.|\n)*games not in games'):
        run_export(run, tmp_path / 'export', players_per_tier=None)
    assert not (tmp_path / 'export').exists()


# --- command line and app --------------------------------------------------------------

def test_command_line(run, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv(settings.USER_ID_SALT_ENV, SALT)
    out = tmp_path / 'export'
    assert export.main([str(run), '--out', str(out), '--players-per-tier', '2']) == 0
    printed = capsys.readouterr().out
    assert RUN_ID in printed and 'STEAM_APP_DATA_DIR' in printed and 'from STEAM_APP_USER_ID_SALT' in printed
    assert f'STEAM_APP_DATA_DIR = "{out}"' in printed                    # a command to paste
    assert export.main([str(tmp_path / 'missing'), '--out', str(tmp_path / 'x')]) == 1
    assert 'Run folder not found' in capsys.readouterr().err


def test_a_relative_out_folder_starts_at_the_repository_root(run, monkeypatch):
    seen = []

    def stop(out, run_dir, overwrite):  # record the folder, write nothing
        seen.append(out)
        raise export.ExportError('stop')
    monkeypatch.setattr(export, 'check_out_dir', stop)
    with pytest.raises(export.ExportError, match='stop'):
        export.export_run(run, 'data/app_export')
    assert seen == [settings.ROOT / 'data' / 'app_export']


def test_help_explains_the_steps(capsys):
    with pytest.raises(SystemExit):
        export.main(['--help'])
    text = capsys.readouterr().out
    assert 'STEAM_APP_DATA_DIR' in text and '--players-per-tier' in text and '--all-players' in text


def test_the_app_runs_on_the_export(run, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=None)
    monkeypatch.setenv(settings.DATA_DIR_ENV, str(out))
    at = AppTest.from_file(str(settings.ROOT / 'app' / 'Home.py'), default_timeout=30).run()
    assert not at.exception
    assert any('pass the data contract' in s.value for s in at.success)
    assert any(RUN_ID in m.value for m in at.markdown)
    assert any('sample' in w.value for w in at.warning)
    player = contract.anonymize_user_id('js41637', SALT)
    at.session_state['player_id'] = player
    at.switch_page('pages/1_Player_lookup.py').run()
    assert not at.exception
    assert at.metric[0].value == 'warm'
