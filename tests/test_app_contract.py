"""The app's data contract (app/contract.py) and its mock data (app/make_mock_data.py)."""
import math
import re

import pandas as pd
import pyarrow as pa
import pytest

from app import contract, settings
from app.make_mock_data import make_tables, write_mock_data

ROOT = settings.ROOT


@pytest.fixture(scope='module')
def frames():
    return make_tables()


def to_arrow(frame):
    return frame if isinstance(frame, pa.Table) else pa.Table.from_pandas(frame, preserve_index=False)


def copy(frames):
    return {name: frame.copy(deep=True) for name, frame in frames.items()}


# --- mock data ---------------------------------------------------------------

def test_mock_data_passes_the_contract(tmp_path):
    write_mock_data(tmp_path)
    assert contract.validate_folder(tmp_path) == {name: [] for name in [*contract.TABLES, 'cross-table']}


def test_mock_data_is_deterministic(frames):
    again = make_tables()
    for name in contract.TABLES:
        pd.testing.assert_frame_equal(frames[name], again[name])


def test_committed_mock_data_matches_the_generator(frames):
    for name, frame in frames.items():
        expected = contract.to_frame(
            pa.Table.from_pandas(frame, schema=contract.arrow_schema(name), preserve_index=False))
        pd.testing.assert_frame_equal(contract.read_table(settings.MOCK_DATA_DIR, name), expected,
                                      obj=f'{name} (rerun python app/make_mock_data.py)')


def test_tables_pass_without_casting_to_the_schema(frames):
    assert not any(contract.validate_tables({n: to_arrow(f) for n, f in frames.items()}).values())


# --- one table -----------------------------------------------------------------

def set_value(column, row, value):
    def mutate(frame):
        frame[column] = frame[column].astype(object)
        frame.at[frame.index[row], column] = value
        return frame
    return mutate


def drop_one_rank(frame):
    first = frame[['user_id', 'model']].iloc[0]
    return frame[~((frame['user_id'] == first['user_id']) & (frame['model'] == first['model']) & (frame['rank'] == 3))]


def with_nan(frame):
    table = to_arrow(frame)
    values = table.column('exposure_score').to_numpy().copy()
    values[0] = math.nan
    return table.set_column(table.schema.get_field_index('exposure_score'), 'exposure_score',
                            pa.array(values, from_pandas=False))


def as_int32(frame):
    table = to_arrow(frame)
    i = table.schema.get_field_index('library_owned_games')
    return table.set_column(i, 'library_owned_games', table.column(i).cast(pa.int32()))


def first_owner_row(frame):
    return int((frame['library_owned_games'] > 0).to_numpy().argmax())


KEY = ['user_id', 'model', 'bundle_rank']


def first_bundle(frame, games=4, widened=False):
    """Mask of the rows of the first bundle with `games` games (and that budget_widened)."""
    sizes = frame.groupby(KEY)['position'].transform('size')
    first = frame[(sizes == games) & (frame['budget_widened'] == widened)].iloc[0]
    return (frame[KEY] == first[KEY]).all(axis=1)


def on_first_bundle(**values):
    """Set columns on every row of the first 4-game bundle; callables get the current column."""
    def mutate(frame):
        rows = first_bundle(frame)
        for column, value in values.items():
            frame.loc[rows, column] = value(frame.loc[rows, column]) if callable(value) else value
        return frame
    return mutate


def drop_position(position, games=4):
    def mutate(frame):
        return frame[~(first_bundle(frame, games) & (frame['position'] == position))]
    return mutate


def repeat_a_game(frame):
    """Put a game of a player's bundle 1 into their bundle 2 (same model), keeping the money consistent."""
    second = frame[frame['bundle_rank'] == 2].iloc[0]
    same = (frame['user_id'] == second['user_id']) & (frame['model'] == second['model'])
    source = frame[same & (frame['bundle_rank'] == 1) & (frame['position'] == 2)].iloc[0]
    target = frame.index[same & (frame['bundle_rank'] == 2) & (frame['position'] == 2)][0]
    frame.loc[target, ['item_id', 'list_price']] = [source['item_id'], source['list_price']]
    rows = same & (frame['bundle_rank'] == 2)
    total = round(frame.loc[rows, 'list_price'].sum(), 2)
    frame.loc[rows, ['list_total', 'bundle_price', 'budget_widened']] = [total, round(total * 0.75, 2), True]
    return frame


BROKEN = {
    'missing column': ('player_profile', lambda f: f.drop(columns='backlog_share'), 'missing columns'),
    'extra column': ('player_profile', lambda f: f.assign(steam_id='76561197970982479'), 'not in the contract'),
    'wrong type': ('player_profile', as_int32, 'expected int64'),
    'raw username': ('player_profile', set_value('user_id', 0, 'js41637'), 'do not match'),
    'unknown tier': ('player_profile', set_value('user_tier', 0, 'hot'), 'not in'),
    'backlog share above 1': ('player_profile', set_value('backlog_share', 0, 1.5), 'values above 1.0'),
    'backlog share not the ratio': ('player_profile', lambda f: set_value(
        'backlog_share', first_owner_row(f), 0.123456)(f), 'backlog_share is not'),
    'null in required column': ('recommendations', set_value('reason_text', 0, None), 'null values'),
    'unknown reason type': ('recommendations', set_value('reason_type', 0, 'vibes'), 'not in'),
    'rank gap': ('recommendations', drop_one_rank, 'without gaps'),
    'duplicate key': ('games', lambda f: pd.concat([f, f.head(1)]), 'duplicate keys'),
    'price without can_price': ('games', lambda f: f.assign(can_price=True), 'can_price does not match'),
    'score above clip': ('player_genres', set_value('exposure_score', 0, 2.0), 'above 1.5'),
    'NaN instead of null': ('player_genres', with_nan, 'NaN'),
    'play status mismatch': ('player_library', lambda f: f.assign(play_status='played'), 'play_status does not match'),
    'bundle of two': ('bundles', lambda f: drop_position(3, games=3)(f), 'without 3-5 games'),
    'bundle position gap': ('bundles', drop_position(2), 'position is not 1..n without gaps'),
    'bundle value differs between rows': ('bundles', lambda f: f.assign(
        budget_high=f['budget_high'].where(f.index != f.index[0], f['budget_high'].iat[0] + 5)),
        'budget_high differs between the rows of one bundle'),
    'game twice in a player\'s bundles': ('bundles', repeat_a_game, "appears twice in one player's bundles"),
    'bundle total not the sum': ('bundles', on_first_bundle(list_total=lambda t: t + 1.0), 'not the sum'),
    'bundle price not total less discount': ('bundles', on_first_bundle(bundle_price=lambda p: p - 1.0,
                                                                        budget_widened=True), 'less the discount'),
    'bundle price above total': ('bundles', on_first_bundle(discount=0.0, bundle_price=lambda p: p * 2,
                                                            budget_widened=True), 'above list_total'),
    'bundle outside its band, not widened': ('bundles', on_first_bundle(budget_low=0.0, budget_high=1.0),
                                             'outside the budget band but budget_widened is false'),
    'unknown budget source': ('bundles', set_value('budget_source', 0, 'wallet'), 'not in'),
    'genre_match in a bundle': ('bundles', set_value('reason_type', 0, 'genre_match'), 'not in'),
    'because on a popular bundle game': ('bundles', lambda f: set_value(
        'because_item_id', int((f['reason_type'] == 'popular').to_numpy().argmax()), '900000')(f),
        'because_item_id is set for a reason other than'),
    'discount above 1': ('bundles', set_value('discount', 0, 1.5), 'above 1.0'),
    'ndcg above hit rate': ('metrics', lambda f: f.assign(ndcg=f['hit_rate'] + 0.01), 'ndcg is above hit_rate'),
    'params not JSON': ('metrics', set_value('params', 0, 'rank=32'), 'not a JSON object'),
    'can_bundle mismatch': ('games', lambda f: f.assign(can_bundle=~f['can_bundle']), 'can_bundle is not'),
    'can_anchor mismatch': ('games', lambda f: f.assign(can_anchor=True), 'can_anchor is not'),
    'unknown popularity band': ('games', set_value('popularity_band', 0, 'viral'), 'not in'),
    'eval group not a group': ('player_profile', lambda f: set_value(
        'eval_group', int(f['eval_group'].notna().to_numpy().argmax()), 'some')(f), 'do not match'),
    'band shares do not add up': ('metrics', lambda f: f.assign(popular_share=0.0), 'do not add up to 1'),
    'band shares partly null': ('metrics', set_value('mid_share', 0, None), 'all known or all null'),
    'reversed tier edges': ('run_settings', lambda f: f.assign(user_tier_low=30), 'user_tier_low is not below'),
    'eval edges below the split minimum': ('run_settings', lambda f: f.assign(eval_group_low=3), 'smallest training'),
    'two settings rows': ('run_settings', lambda f: pd.concat([f, f.assign(run_id='other')]), 'expected one row'),
    'bad export time': ('run_settings', set_value('exported_at', 0, 'yesterday'), 'do not match'),
    'unknown run mode': ('run_settings', set_value('mode', 0, 'test'), 'not in'),
    'two default models': ('models', lambda f: f.assign(is_default=True), 'exactly one default'),
    'no default model': ('models', lambda f: f.assign(is_default=False), 'exactly one default'),
    'shared model label': ('models', set_value('label', 1, 'Popular'), 'share a label'),
    'model position gap': ('models', lambda f: f.assign(position=f['position'] * 2), 'without gaps'),
    'because on a popular pick': ('recommendations', lambda f: set_value(
        'because_item_id', int((f['reason_type'] == 'popular').to_numpy().argmax()), '900000')(f),
        'because_item_id is set for a reason other than'),
}


@pytest.mark.parametrize('case', BROKEN, ids=list(BROKEN))
def test_validate_table_catches(frames, case):
    name, mutate, expected = BROKEN[case]
    problems = contract.validate_table(name, to_arrow(mutate(frames[name].copy(deep=True))))
    assert any(expected in p for p in problems), problems


# --- across tables -------------------------------------------------------------

def recommend_owned_game(frames):
    library, recs = frames['player_library'], frames['recommendations']
    owner = library['user_id'].iat[0]
    row = recs.index[recs['user_id'] == owner][0]
    recs.at[row, 'item_id'] = library['item_id'].iat[0]
    return frames


def point_to(frames, owned):
    """Set because_item_id of the first ALS-reason pick to a game its player owns (or does not own)."""
    recs, library = frames['recommendations'], frames['player_library']
    row = recs.index[recs['because_item_id'].notna()][0]
    mine = set(library.loc[library['user_id'] == recs.at[row, 'user_id'], 'item_id'])
    recs.at[row, 'because_item_id'] = (sorted(mine)[0] if owned
                                       else next(i for i in frames['games']['item_id'] if i not in mine))
    return frames


def wrong_list_price(frames):
    """A bundle game priced $1 above games, with list_total and bundle_price that add up to it."""
    bundles = frames['bundles']
    rows = first_bundle(bundles)
    bundles.loc[bundles.index[rows][0], 'list_price'] += 1.0
    total = round(bundles.loc[rows, 'list_price'].sum(), 2)
    bundles.loc[rows, ['list_total', 'bundle_price', 'budget_widened']] = [total, round(total * 0.75, 2), True]
    return frames


def anchor_not_first(frames):
    """Swap positions 1 and 2 of a bundle: a lesser-known game at position 1."""
    bundles = frames['bundles']
    rows = first_bundle(bundles)
    bundles.loc[rows, 'position'] = bundles.loc[rows, 'position'].map({1: 2, 2: 1}).fillna(bundles.loc[rows, 'position'])
    bundles['position'] = bundles['position'].astype('int64')
    return frames


def bundle_because_not_owned(frames):
    bundles, library = frames['bundles'], frames['player_library']
    row = bundles.index[bundles['because_item_id'].notna()][0]
    mine = set(library.loc[library['user_id'] == bundles.at[row, 'user_id'], 'item_id'])
    bundles.at[row, 'because_item_id'] = next(i for i in frames['games']['item_id'] if i not in mine)
    return frames


def settings_with(**values):
    return lambda f: {**f, 'run_settings': f['run_settings'].assign(**values)}


def unbundleable_bundle_game(frames):
    games = frames['games']
    row = games.index[games['item_id'] == frames['bundles']['item_id'].iat[0]][0]
    for column, value in [('list_price', None), ('can_price', False), ('can_bundle', False), ('can_anchor', False)]:
        games[column] = games[column].astype(object)
        games.at[row, column] = value
    games['list_price'] = games['list_price'].astype('float64')
    return frames


CROSS = {
    'owned game recommended': (recommend_owned_game, 'already owns'),
    'unknown game': (lambda f: {**f, 'recommendations': set_value('item_id', 0, '1')(f['recommendations'])},
                     'not in games'),
    'unknown player': (lambda f: {**f, 'player_genres': set_value('user_id', 0, 'u000000000000')(f['player_genres'])},
                       'not in player_profile'),
    'bundle price not as in games': (wrong_list_price, 'bundles: list_price differs from games'),
    'bundle anchor not an anchor': (anchor_not_first, 'position 1 is not an anchor'),
    'bundle because game not owned': (bundle_because_not_owned,
                                      'bundles: 1 because_item_id values the player does not own'),
    'library and profile disagree': (lambda f: {**f, 'player_library': f['player_library'].iloc[1:]},
                                     'differ from player_profile'),
    'tiers not from the edges': (settings_with(user_tier_low=2, user_tier_high=3), 'user_tier does not follow'),
    'eval groups not from the edges': (settings_with(eval_group_low=8), 'eval_group is not one of'),
    'bands not from the edges': (settings_with(popularity_band_high=1000), 'popularity_band does not follow'),
    'metrics of another run': (lambda f: {**f, 'metrics': f['metrics'].assign(run_id='other-run')},
                               'run_id is not the run'),
    'bundle game cannot be bundled': (unbundleable_bundle_game, 'cannot be bundled'),
    'because game not owned': (lambda f: point_to(f, owned=False), 'because_item_id values the player does not own'),
    'because game unknown': (lambda f: {**f, 'recommendations': f['recommendations'].assign(
        because_item_id=f['recommendations']['because_item_id'].where(
            f['recommendations']['because_item_id'].isna(), '1'))}, 'because_item_id values not in games'),
    'model not in models': (lambda f: {**f, 'models': f['models'].iloc[1:].assign(position=lambda m: m['position'] - 1)},
                            'models not in models'),
}


def test_empty_models_table_allows_any_model(frames):
    tables = {n: to_arrow(f) for n, f in copy(frames).items()}
    tables['models'] = contract.arrow_schema('models').empty_table()
    assert not any(contract.validate_tables(tables).values())


def test_mock_because_items_are_owned_and_named(frames):
    tables = {n: to_arrow(f) for n, f in point_to(copy(frames), owned=True).items()}
    assert not contract.validate_tables(tables)['cross-table']
    recs = frames['recommendations']
    assert recs['because_item_id'].notna().any() and recs['user_id'].nunique() == len(frames['player_profile'])
    als = set(recs.loc[recs['model'] == 'als_preference_weight_r64_a20', 'user_id'])
    assert 0 < len(als) < len(frames['player_profile'])   # some players fall back to the default model


def test_bundle_money_checks_allow_cent_rounding(frames):
    bundles = frames['bundles'].copy(deep=True)
    rows = first_bundle(bundles)
    bundles.loc[rows, 'list_total'] += 0.01                                 # a cent off the sum
    bundles.loc[rows, 'bundle_price'] += 0.01                               # a cent off total x (1 - discount)
    edge = first_bundle(bundles, games=3)
    bundles.loc[edge, 'budget_high'] = bundles.loc[edge, 'bundle_price'] - 0.01  # a cent over the band
    assert contract.validate_table('bundles', to_arrow(bundles)) == []


def test_mock_bundles_follow_track_a(frames):
    bundles, games = frames['bundles'], frames['games'].set_index('item_id')
    one = bundles.drop_duplicates(KEY)
    assert set(bundles['model']) == {'global_popularity', 'als_preference_weight_r64_a20_gem4'}
    assert games.loc[bundles.loc[bundles['position'] == 1, 'item_id'], 'can_anchor'].all()
    assert one['budget_widened'].any() and set(one['budget_source']) == {'own_library', 'all_players'}
    assert one['bundle_reason'].notna().any() and one['bundle_reason'].isna().any()
    assert (one['discount'] == 0.25).all()


@pytest.mark.parametrize('case', CROSS, ids=list(CROSS))
def test_validate_tables_catches(frames, case):
    mutate, expected = CROSS[case]
    result = contract.validate_tables({n: to_arrow(f) for n, f in mutate(copy(frames)).items()})
    assert any(expected in p for p in result['cross-table']), result


def test_read_table_raises_on_a_broken_table(tmp_path, frames):
    to_arrow(frames['games']).drop_columns(['name']).to_pandas().to_parquet(tmp_path / 'games.parquet')
    with pytest.raises(contract.ContractError, match='missing columns'):
        contract.read_table(tmp_path, 'games')


# --- IDs and settings ------------------------------------------------------------

def test_anonymized_ids_are_stable_and_salted(monkeypatch):
    monkeypatch.delenv(settings.USER_ID_SALT_ENV, raising=False)
    first = contract.anonymize_user_id('js41637')
    assert re.fullmatch(contract.USER_ID_PATTERN, first)
    assert first == contract.anonymize_user_id('js41637', salt=settings.DEFAULT_USER_ID_SALT)
    assert first != contract.anonymize_user_id('js41637', salt='another salt')
    monkeypatch.setenv(settings.USER_ID_SALT_ENV, 'another salt')
    assert contract.anonymize_user_id('js41637') == contract.anonymize_user_id('js41637', salt='another salt')


def test_data_dir_is_configurable(monkeypatch):
    monkeypatch.delenv(settings.DATA_DIR_ENV, raising=False)
    assert settings.data_dir() == settings.MOCK_DATA_DIR and settings.using_mock_data()
    monkeypatch.setenv(settings.DATA_DIR_ENV, 'data/app_export')
    assert settings.data_dir() == ROOT / 'data' / 'app_export' and not settings.using_mock_data()


def test_docs_name_every_table_and_column():
    text = (ROOT / 'docs' / 'data_contract.md').read_text(encoding='utf-8')
    missing = [f'{t.name}.{c}' for t in contract.ALL_TABLES.values() for c in [t.name, *t.column_names]
               if f'`{c}`' not in text]
    assert not missing, f'docs/data_contract.md does not mention {missing}'
