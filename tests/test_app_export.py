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
SETTINGS = {'mode': 'sample', 'user_tier_edges': [3, 6], 'eval_group_edges': [3, 5], 'popularity_band_edges': [1, 2],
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

# Track B's chosen models (models/chosen_models.json), in picker order; the blend is the default
POP, GENRE, ALS, GEM, BLEND = CHOSEN = ['global_popularity', 'genre_popularity', 'als_r64', 'als_r64_gem4', 'blend_K10']
LABELS = ['Popular', 'Popular in your genre', 'ALS', 'ALS + gem boost', 'Blend (final)']
TUNING = 'als_r32'        # a tuning run: has lists and results in the run, but is not chosen
POPULARITY_ORDER = ['10', '20', '30', '40', '60', '50', '70']   # recommendable games, most played first
# ALS lists (only players with a liked training game): player -> [(game, reason, because)]
ALS_LISTS = {
    'mid_gamer': [('60', 'similar_players', '30'), ('70', 'hidden_gem', '30')],
    '76561198000000001': [('50', 'similar_players', '60')],
}
# Track A's bundles (models/bundles, one row per game): (player, model, bundle_rank, budget, widened, bundle_reason,
# [(game, reason_type, because)]). Popular games 30 and 40 can anchor (popularity band edges [1, 2]).
BUNDLES = [
    ('cold_kid', POP, 1, (0.0, 40.0, 'all_players'), False, None,
     [('40', 'popular', None), ('20', 'popular', None), ('50', 'popular', None)]),
    ('empty_owner', POP, 1, (0.0, 40.0, 'all_players'), False, 'Players who play Neon Circuit are 2.0x as likely '
     'to also play Iron Harbor (20% of them do).',
     [('30', 'popular', None), ('10', 'popular', None), ('20', 'popular', None), ('50', 'popular', None)]),
    ('idle_buyer', GEM, 1, (30.0, 40.0, 'own_library'), True, None,                      # widened: below the band
     [('30', 'similar_players', '10'), ('50', 'hidden_gem', '80'), ('60', 'hidden_gem', None)]),   # 80: nulled
    ('empty_owner', TUNING, 1, (0.0, 40.0, 'all_players'), False, None,                 # not a chosen model
     [('40', 'similar_players', None), ('10', 'hidden_gem', None), ('20', 'hidden_gem', None)]),
]
GEM_LISTS = {
    'mid_gamer': [('70', 'hidden_gem', '30'), ('60', 'similar_players', None)],      # no pointer: generic text
    '76561198000000001': [('50', 'hidden_gem', '80')],                              # 80 is not owned: nulled
}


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


def unowned(user):
    mine = {item for item, _ in LIBRARIES[user]}
    return [item for item in POPULARITY_ORDER if item not in mine]


def make_recommendations(run):
    """models/recommendations as 05_recommendations writes it: raw user IDs, one Parquet file."""
    rows = []

    def add(model, user, picks, scored=True):
        for rank, (item, reason, because) in enumerate(picks, start=1):
            rows.append({'user_id': user, 'model': model, 'rank': rank, 'item_id': item,
                         'score': 1.0 / rank if scored else None, 'reason_type': reason, 'because_item_id': because})
    for user in LIBRARIES:
        add(POP, user, [(item, 'popular', None) for item in unowned(user)], scored=False)
        add(GENRE, user, [(item, 'genre_match' if 'Action' in GAMES[item][1] else 'popular', None)
                          for item in unowned(user)], scored=False)
        blend = [(item, 'popular', None) for item in unowned(user)]
        if user in ALS_LISTS:
            add(ALS, user, ALS_LISTS[user])
            add(GEM, user, GEM_LISTS[user])
            add(TUNING, user, ALS_LISTS[user])
            blend = [GEM_LISTS[user][0]] + [pick for pick in blend if pick[0] != GEM_LISTS[user][0][0]]
        if user == 'mid_gamer':
            blend[-1] = (blend[-1][0], 'popular', '30')     # a pointer on a popular pick: nulled
        add(BLEND, user, blend)
    recs = pd.DataFrame(rows).astype({'rank': 'int64', 'score': 'float64'})
    (run / 'models/recommendations').mkdir(parents=True)
    recs.to_parquet(run / 'models/recommendations/part-0.parquet', index=False)
    models = [{'model': m, 'label': label, 'params': {}} for m, label in zip(CHOSEN, LABELS)]
    models[-1]['default'] = True
    (run / 'models/chosen_models.json').write_text(json.dumps({'run_id': RUN_ID, 'top_k': 20, 'models': models}),
                                                   encoding='utf-8')
    return recs


def bundle_rows(bundles=BUNDLES):
    rows = []
    for user, model, rank, (low, high, source), widened, reason, games in bundles:
        total = round(sum(GAMES[item][2] for item, _, _ in games), 2)
        for position, (item, reason_type, because) in enumerate(games, start=1):
            rows.append({'user_id': user, 'model': model, 'bundle_rank': rank, 'position': position, 'item_id': item,
                         'list_price': GAMES[item][2], 'reason_type': reason_type, 'because_item_id': because,
                         'list_total': total, 'bundle_price': round(total * 0.75, 2), 'discount': 0.25,
                         'budget_low': low, 'budget_high': high, 'budget_source': source, 'budget_widened': widened,
                         'anchor_item_id': games[0][0], 'bundle_reason': reason})
    return pd.DataFrame(rows).astype({'bundle_reason': 'string'})


def make_bundles(run, bundles=BUNDLES):
    """models/bundles as 07_bundles + 08_bundle_rules write it: raw user IDs, anchor_item_id, one Parquet file."""
    folder = run / 'models/bundles'
    folder.mkdir(parents=True, exist_ok=True)
    bundle_rows(bundles).to_parquet(folder / 'part-0.parquet', index=False)


def make_run(base, evaluation=True, models=True):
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
    popularity['popularity_band'] = contract.popularity_bands(popularity['train_players'],
                                                              *SETTINGS['popularity_band_edges'])
    popularity['can_anchor'] = ((popularity['popularity_band'] == 'popular') & popularity['can_bundle']
                                & (popularity['list_price'].fillna(0) > 0))
    write_spark_folder(run / 'features/game_popularity', popularity)

    (run / 'reports').mkdir()
    (run / 'reports/03_user_cleaning.json').write_text(json.dumps(
        {'run_id': RUN_ID, 'step': '03_user_cleaning', 'mode': 'sample', 'parameters': SETTINGS}), encoding='utf-8')
    if models:
        make_recommendations(run)
        make_bundles(run)
    if evaluation:
        (run / 'evaluation').mkdir()
        write_result(run / 'evaluation/global_popularity__validation.json', reportable=True)
        write_result(run / 'evaluation/old_model__validation.json', reportable=False)
        if models:
            for model in [*CHOSEN, TUNING]:
                for split in ['validation', 'test']:
                    if (model, split) not in [(BLEND, 'test'), (TUNING, 'test')]:   # the blend has no test file
                        write_result(run / f'evaluation/{model}__{split}.json', reportable=True)
    return run


def write_result(path, reportable):
    """A harness result (evaluation/harness.py evaluate) for two groups, two answer sets and K 5, 10."""
    model, split = path.stem.split('__')
    metric = lambda players, answer_set, n, hit: {
        'model': model, 'split': split, 'players': players, 'answer_set': answer_set,
        'answers': n, 'hit@5': hit if n else None, 'ndcg@5': hit / 2 if n else None,
        'hit@10': min(1.0, 2 * hit) if n else None, 'ndcg@10': hit if n else None}
    beyond = {'catalog_coverage': 0.5, 'popular_share': 0.5, 'mid_share': 0.25, 'little_known_share': 0.25,
              'novelty_bits': 1.5}
    result = {'model': model, 'split': split, 'ks': [5, 10], 'players': 2,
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


def anon(raw):
    return contract.anonymize_user_id(raw, SALT)


# --- the export ------------------------------------------------------------------------

def test_export_passes_the_contract(run, tmp_path):
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    assert contract.validate_folder(out) == {name: [] for name in [*contract.TABLES, 'cross-table']}
    assert summary['rows']['player_profile'] == len(LIBRARIES)
    assert summary['rows']['player_library'] == sum(map(len, LIBRARIES.values()))
    assert summary['rows']['bundles'] == 3 + 4 + 3                         # the tuning model's bundle is left out
    assert summary['rows']['models'] == len(CHOSEN) and summary['rows']['recommendations'] > 0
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


def test_metrics_come_from_reportable_results(tmp_path):
    run = make_run(tmp_path / 'runs', models=False)  # an older run: every result in evaluation/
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


def test_metrics_cover_the_chosen_models_on_both_splits(run, tmp_path):
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    metrics = read(out, 'metrics')
    assert set(metrics['model']) == set(CHOSEN)                            # no tuning run, no old_model
    splits = metrics.groupby('model')['split'].agg(lambda s: sorted(set(s))).to_dict()
    assert splits == {**{m: ['test', 'validation'] for m in CHOSEN}, BLEND: ['validation']}
    assert any(f'{BLEND}__test.json' in note for note in summary['notes'])


def test_models_come_from_chosen_models(run, tmp_path):
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=None)
    models = read(out, 'models')
    assert models['model'].tolist() == CHOSEN and models['label'].tolist() == LABELS
    assert models['position'].tolist() == [1, 2, 3, 4, 5]
    assert models.loc[models['is_default'], 'model'].tolist() == [BLEND]


def test_recommendations_are_the_chosen_lists_anonymized(run, tmp_path):
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    recs = read(out, 'recommendations')
    assert set(recs['model']) == set(CHOSEN)                               # the tuning run is left out
    assert any(TUNING in note for note in summary['notes'])
    assert set(recs['user_id']) <= set(read(out, 'player_profile')['user_id'])
    cold = recs[(recs['user_id'] == anon('cold_kid')) & (recs['model'] == POP)]
    assert cold['item_id'].tolist() == unowned('cold_kid') and cold['score'].isna().all()
    als = recs[recs['model'] == ALS].set_index(['user_id', 'item_id'])
    assert als.loc[(anon('mid_gamer'), '70'), 'score'] == 0.5


def test_als_lists_only_for_players_with_a_liked_game(run, tmp_path):
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    recs = read(out, 'recommendations')
    covered = recs.groupby('model')['user_id'].agg(set).to_dict()
    with_games = {anon(u) for u in LIBRARIES if unowned(u)}                 # js41637 owns every game
    assert covered[POP] == covered[GENRE] == covered[BLEND] == with_games
    assert covered[ALS] == covered[GEM] == {anon(u) for u in ALS_LISTS}
    assert any(note.startswith(f'{ALS}: 4 of 6 demo players have no list') for note in summary['notes'])


def test_reason_text_follows_the_templates(run, tmp_path):
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    recs = read(out, 'recommendations').set_index(['user_id', 'model', 'item_id'])
    mid, other = anon('mid_gamer'), anon('76561198000000001')
    def row(user, model, item):
        because, text = recs.loc[(user, model, item), ['because_item_id', 'reason_text']]
        return [None if pd.isna(because) else because, text]
    assert row(mid, ALS, '60') == ['30', 'Because you played Neon Circuit']
    assert row(mid, ALS, '70') == ['30', 'A lesser-known game, because you played Neon Circuit']
    assert row(mid, GEM, '60') == [None, 'Players with libraries like yours play this']
    assert row(other, GEM, '50') == [None, 'A lesser-known game players like you enjoy']   # 80 is not owned
    assert row(mid, BLEND, '60') == [None, 'One of the most-played games among players in our data']
    # nulled: 80 in the gem list and the blend (copied from it), and the pointer on the popular pick
    assert any('set 3 because_item_id values to null' in note for note in summary['notes'])
    # genre_match names the player's main genre; cold_kid's only played training game is Action
    assert row(anon('cold_kid'), GENRE, '60') == [None, 'A top game in Action, your most-played genre']


def test_bundles_are_anonymized_with_reason_text(run, tmp_path):
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    bundles = read(out, 'bundles')
    assert 'anchor_item_id' not in bundles.columns                         # the game at position 1 is the anchor
    assert set(bundles['model']) == {POP, GEM}
    assert any(f'left out bundles of models not in models/chosen_models.json: {TUNING}' in n for n in summary['notes'])
    assert set(bundles['user_id']) == {anon('cold_kid'), anon('empty_owner'), anon('idle_buyer')}
    gem = bundles[bundles['model'] == GEM].set_index('item_id')
    assert gem['position'].tolist() == [1, 2, 3] and gem['budget_widened'].all()
    assert gem.loc['30', ['because_item_id', 'reason_text']].tolist() == ['10', 'Because you played Iron Harbor']
    assert pd.isna(gem.loc['50', 'because_item_id'])                      # 80 is not owned: nulled
    assert gem.loc['50', 'reason_text'] == 'A lesser-known game players like you enjoy'
    assert any('bundles: set 1 because_item_id values to null' in note for note in summary['notes'])
    assert gem['bundle_price'].iat[0] == round((19.99 + 0.99) * 0.75, 2) and gem['discount'].iat[0] == 0.25
    assert gem['budget_source'].iat[0] == 'own_library' and gem['bundle_reason'].isna().all()
    pop = bundles[(bundles['model'] == POP) & (bundles['user_id'] == anon('empty_owner'))]
    assert pop['bundle_reason'].str.startswith('Players who play Neon Circuit').all() and len(pop) == 4
    assert set(pop['reason_text']) == {'One of the most-played games among players in our data'}
    assert any(note == f'bundles: {GEM} has bundles for 1 of 6 demo players' for note in summary['notes'])


def test_without_chosen_models_every_bundle_model_is_kept(run, tmp_path):
    (run / 'models/chosen_models.json').unlink()
    run_export(run, tmp_path / 'export', players_per_tier=None)
    assert set(read(tmp_path / 'export', 'bundles')['model']) == {POP, GEM, TUNING}


def test_a_run_without_bundles_gets_an_empty_table(run, tmp_path):
    import shutil
    shutil.rmtree(run / 'models/bundles')
    summary = run_export(run, tmp_path / 'export', players_per_tier=None)
    assert summary['rows']['bundles'] == 0 and summary['rows']['recommendations'] > 0
    assert any('no models/bundles/: bundles is empty' in note for note in summary['notes'])


def test_an_owned_game_in_a_bundle_fails_the_export(run, tmp_path):
    owned = [(user, model, rank, budget, widened, reason,
              [('10', kind, because) if item == '20' and user == 'cold_kid' else (item, kind, because)
               for item, kind, because in games])
             for user, model, rank, budget, widened, reason, games in BUNDLES]   # cold_kid owns 10
    make_bundles(run, owned)
    with pytest.raises(ValueError, match='nothing was written(.|\n)*bundles: 1 recommended games the player already'):
        run_export(run, tmp_path / 'export', players_per_tier=None)


def test_genre_match_without_a_main_genre_gets_the_general_sentence():
    recs = pd.DataFrame({'user_id': ['a'], 'reason_type': ['genre_match'], 'because_item_id': [None]})
    assert export.reason_texts(recs, pd.Series(dtype=object), pd.Series(dtype=object)) == [
        'A top game in your favourite genres']


@pytest.fixture
def spark_or_skip(request):
    """conftest's Spark session; skips (instead of erroring) on machines without Java 17, and in an app-only
    environment run with --noconftest (no spark fixture)."""
    try:
        return request.getfixturevalue('spark')
    except pytest.FixtureLookupError:
        pytest.skip('no spark fixture (run without tests/conftest.py)')
    except RuntimeError as error:
        pytest.skip(f'Spark cannot start here: {error}')


def test_main_genres_match_the_harness(spark_or_skip):
    from evaluation import harness
    spark = spark_or_skip
    scores = pd.DataFrame([  # ties on exposure_weight go to the first name; unplayed genres never count
        ('a', 'Action', 2, 1.5), ('a', 'Indie', 3, 1.5), ('a', 'RPG', 1, 0.5),
        ('b', 'Racing', 0, 9.0), ('b', 'Strategy', 1, 0.2),
        ('c', 'Action', 0, 0.0),
        ('d', 'Casual', 4, 2.0), ('d', 'Adventure', 1, 2.5)],
        columns=['user_id', 'genre', 'played_games', 'exposure_weight'])
    expected = {r['user_id']: r['main_genre']
                for r in harness.main_genres(spark.createDataFrame(scores)).collect()}
    assert export.main_genres(scores).to_dict() == expected == {'a': 'Action', 'b': 'Strategy', 'd': 'Adventure'}


def test_top_k_cuts_long_lists(run, tmp_path, monkeypatch):
    monkeypatch.setattr(export, 'TOP_K', 2)
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=None)
    assert read(out, 'recommendations').groupby(['user_id', 'model']).size().max() == 2


def test_an_owned_game_in_a_list_fails_the_export(run, tmp_path):
    path = run / 'models/recommendations/part-0.parquet'
    recs = pd.read_parquet(path)
    first = recs.index[(recs['user_id'] == 'cold_kid') & (recs['model'] == POP)][0]
    recs.loc[first, 'item_id'] = '10'                                      # cold_kid owns 10
    recs.to_parquet(path, index=False)
    with pytest.raises(ValueError, match='nothing was written(.|\n)*already owns'):
        run_export(run, tmp_path / 'export', players_per_tier=None)
    assert not (tmp_path / 'export').exists()


def test_a_run_without_models_gets_empty_models_and_recommendations(tmp_path):
    run = make_run(tmp_path / 'runs', models=False)
    out = tmp_path / 'export'
    summary = run_export(run, out, players_per_tier=None)
    assert summary['rows']['models'] == summary['rows']['recommendations'] == 0
    assert any('chosen_models.json' in note for note in summary['notes'])
    assert contract.validate_folder(out) == {name: [] for name in [*contract.TABLES, 'cross-table']}


def test_chosen_models_without_lists_give_empty_recommendations(run, tmp_path):
    import shutil
    shutil.rmtree(run / 'models/recommendations')
    summary = run_export(run, tmp_path / 'export', players_per_tier=None)
    assert summary['rows']['models'] == len(CHOSEN) and summary['rows']['recommendations'] == 0
    assert any('models/recommendations/' in note for note in summary['notes'])


def test_chosen_models_of_another_run_are_refused(run, tmp_path):
    path = run / 'models/chosen_models.json'
    path.write_text(json.dumps({**json.loads(path.read_text(encoding='utf-8')), 'run_id': 'other'}),
                    encoding='utf-8')
    with pytest.raises(export.ExportError, match='for run other'):
        run_export(run, tmp_path / 'export')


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
        popularity_band_edges=(1, 2), demo_players_per_tier=1, exported_at='2026-12-06T12:00:00Z')
    assert settings_row.eval_groups == GROUPS


def test_demo_sample_limits_every_player_table(run, tmp_path):
    out = tmp_path / 'export'
    run_export(run, out, players_per_tier=1)
    profile = read(out, 'player_profile')
    assert profile['user_tier'].value_counts().to_dict() == {t: 1 for t in contract.USER_TIERS}
    for name in ['player_library', 'player_genres', 'recommendations', 'bundles']:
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
    at.switch_page('pages/6_About.py').run()
    assert not at.exception
    assert any('pass the data contract' in s.value for s in at.success)
    assert any(RUN_ID in m.value for m in at.markdown)
    assert any('sample' in w.value for w in at.warning)
    player = contract.anonymize_user_id('js41637', SALT)
    at.session_state['player_id'] = player
    at.switch_page('pages/1_Library.py').run()
    assert not at.exception
    assert any('Tier: warm' in c.value for c in at.caption)
