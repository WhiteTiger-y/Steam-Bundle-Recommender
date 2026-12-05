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
    'bundle of two': ('bundles', set_value('item_ids', 0, ['900000', '900010']), 'without 3-5 items'),
    'ndcg above hit rate': ('metrics', lambda f: f.assign(ndcg=f['hit_rate'] + 0.01), 'ndcg is above hit_rate'),
    'params not JSON': ('metrics', set_value('params', 0, 'rank=32'), 'not a JSON object'),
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


def wrong_list_total(frames):
    frames['bundles']['list_total'] = frames['bundles']['list_total'] + 1.0
    frames['bundles']['bundle_price'] = frames['bundles']['bundle_price'] * 0  # keep bundle_price <= list_total
    return frames


CROSS = {
    'owned game recommended': (recommend_owned_game, 'already owns'),
    'unknown game': (lambda f: {**f, 'recommendations': set_value('item_id', 0, '1')(f['recommendations'])},
                     'not in games'),
    'unknown player': (lambda f: {**f, 'player_genres': set_value('user_id', 0, 'u000000000000')(f['player_genres'])},
                       'not in player_profile'),
    'bundle total': (wrong_list_total, 'sum of the games'),
    'library and profile disagree': (lambda f: {**f, 'player_library': f['player_library'].iloc[1:]},
                                     'differ from player_profile'),
}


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
    missing = [f'{t.name}.{c}' for t in contract.TABLES.values() for c in [t.name, *t.column_names]
               if f'`{c}`' not in text]
    assert not missing, f'docs/data_contract.md does not mention {missing}'
