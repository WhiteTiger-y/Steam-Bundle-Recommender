"""Bundles logic (app/bundles.py) on small frames and the mock data, and the Bundles page in Streamlit's AppTest."""
import json
import math

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app import contract, settings
from app.bundles import (GEM_BANDS, TABLE_COLUMNS, BundleSummary, budget_range, budget_text, bundle_choices,
                         bundle_heading, bundle_table, bundles_to_show, fallback_message, gem_flags, markdown_safe,
                         money, player_bundles, summarize)
from app.data import PLAYER_KEY
from app.make_mock_data import ALS_GEM, BLEND, LABELS, write_mock_data

HOME = str(settings.ROOT / 'app' / 'Home.py')
BUNDLES_PAGE = 'pages/5_Bundles.py'  # relative to Home.py


@pytest.fixture(scope='module')
def tables():
    return {name: contract.read_table(settings.MOCK_DATA_DIR, name) for name in contract.TABLES}


def player_of_tier(tables, tier, with_bundles=True):
    has = set(tables['bundles']['user_id'])
    profile = tables['player_profile']
    for user_id in profile.loc[profile['user_tier'] == tier, 'user_id']:
        if (user_id in has) == with_bundles:
            return user_id
    raise LookupError(f'no {tier} player {"with" if with_bundles else "without"} bundles in the mock data')


# --- the model picker ------------------------------------------------------------

MODELS = pd.DataFrame({'model': ['pop', 'als', 'blend'], 'label': ['Popular', 'ALS', 'Blend'],
                       'is_default': [False, False, True], 'position': [1, 2, 3]})


def make_bundles(rows):
    """rows: (user_id, model, bundle_rank, item_ids, list_total, bundle_price, budget_low, budget_high)."""
    frame = pd.DataFrame(rows, columns=['user_id', 'model', 'bundle_rank', 'item_ids', 'list_total',
                                        'bundle_price', 'budget_low', 'budget_high'])
    frame['reasons'] = frame['item_ids'].map(lambda ids: [f'Reason {i}' for i in ids])
    return frame


BUNDLES = make_bundles([
    ('u1', 'als', 2, ['4', '5', '6'], 30.0, 27.0, 20.0, 40.0),
    ('u1', 'als', 1, ['1', '2', '3'], 20.0, 15.0, 0.0, 20.0),
    ('u1', 'pop', 1, ['1', '2', '4'], 20.0, 18.0, 0.0, 20.0),
    ('u2', 'pop', 1, ['1', '2', '4'], 20.0, 18.0, 0.0, 20.0),
])


def test_choices_list_only_models_with_bundles():
    choices = bundle_choices(MODELS, BUNDLES)
    assert choices.names == ['pop', 'als']
    assert choices.labels == {'pop': 'Popular', 'als': 'ALS'}
    assert choices.default == 'pop'  # the models default (blend) has no bundles: first one that has


def test_choices_keep_the_default_when_it_has_bundles():
    with_blend = pd.concat([BUNDLES, BUNDLES.iloc[[0]].assign(model='blend')], ignore_index=True)
    choices = bundle_choices(MODELS, with_blend)
    assert choices.names == ['pop', 'als', 'blend'] and choices.default == 'blend'
    assert choices.index_of_default() == 2


def test_choices_without_models_or_bundles():
    unknown = BUNDLES.assign(model=BUNDLES['model'].map({'als': 'zeta', 'pop': 'alpha'}))
    choices = bundle_choices(MODELS.iloc[0:0], unknown)
    assert choices.names == ['alpha', 'zeta'] and choices.labels == {'alpha': 'alpha', 'zeta': 'zeta'}
    assert choices.default == 'alpha'
    assert bundle_choices(MODELS, BUNDLES.iloc[0:0]) is None


def test_mock_choices_have_only_the_gem_model(tables):
    choices = bundle_choices(tables['models'], tables['bundles'])
    assert choices.names == [ALS_GEM] and choices.default == ALS_GEM
    assert choices.labels[ALS_GEM] == LABELS[ALS_GEM]


# --- a player's bundles and the fallback -----------------------------------------

def test_player_bundles_in_rank_order():
    assert player_bundles(BUNDLES, 'u1', 'als')['bundle_rank'].tolist() == [1, 2]
    assert player_bundles(BUNDLES, 'u2', 'als').empty


def test_bundles_to_show_the_chosen_model():
    choices = bundle_choices(MODELS, BUNDLES)
    shown = bundles_to_show(BUNDLES, 'u1', 'als', choices)
    assert (shown.model, shown.fell_back, len(shown.rows)) == ('als', False, 2)


def test_bundles_to_show_falls_back_to_a_model_with_bundles():
    choices = bundle_choices(MODELS, BUNDLES)
    shown = bundles_to_show(BUNDLES, 'u2', 'als', choices)
    assert (shown.model, shown.fell_back, len(shown.rows)) == ('pop', True, 1)
    assert fallback_message(choices, 'als', 'pop') == ('**ALS** has no bundles for this player. '
                                                       'Showing bundles from **Popular** instead.')


def test_bundles_to_show_for_a_player_without_bundles():
    choices = bundle_choices(MODELS, BUNDLES)
    shown = bundles_to_show(BUNDLES, 'u3', 'als', choices)
    assert shown.rows.empty and not shown.fell_back and shown.model == 'als'


# --- one bundle: games table and summary -----------------------------------------

GAMES = pd.DataFrame({
    'item_id': ['1', '2', '3', '4'],
    'name': ['Big Hit', 'Small Gem', None, 'Free Mid'],
    'genres_clean': [['Action'], ['RPG', 'Indie'], [], ['Casual']],
    'list_price': [9.99, 4.99, 5.0, 0.0],
    'can_price': [True, True, False, True],
    'popularity_band': ['popular', 'niche', 'popular', 'mid'],
})


def bundle(item_ids, list_total=20.0, bundle_price=15.0, low=0.0, high=20.0):
    return make_bundles([('u1', 'als', 1, item_ids, list_total, bundle_price, low, high)]).iloc[0]


def test_gem_flags_use_the_lesser_known_bands():
    assert GEM_BANDS == ('mid', 'niche')
    assert gem_flags(['1', '2', '4', '9'], GAMES) == [False, True, True, False]


def test_bundle_table_keeps_order_and_numeric_prices():
    table = bundle_table(bundle(['2', '1', '3', '4', '9']), GAMES)
    assert list(table.columns) == TABLE_COLUMNS
    assert table.drop(columns='Price').to_dict('list') == {
        'Game': ['Small Gem', 'Big Hit', 'Unknown game (3)', 'Free Mid', 'Unknown game (9)'],
        'Hidden gem': [True, False, False, True, False],
        'Genres': ['RPG, Indie', 'Action', '–', 'Casual', '–'],
        'Why': ['Reason 2', 'Reason 1', 'Reason 3', 'Reason 4', 'Reason 9'],
    }
    assert table['Price'].dtype == float  # numeric so it sorts; free is 0, unknown NaN
    assert table['Price'].tolist()[:2] == [4.99, 9.99] and table['Price'].iloc[3] == 0.0
    assert math.isnan(table['Price'].iloc[2]) and math.isnan(table['Price'].iloc[4])


def test_summary_of_a_bundle_inside_the_budget():
    summary = summarize(bundle(['1', '2', '4'], list_total=14.98, bundle_price=11.98, low=0.0, high=20.0), GAMES)
    assert summary == BundleSummary(games=3, gems=2, list_total=14.98, bundle_price=11.98, saving=3.0,
                                    saving_share=pytest.approx(3.0 / 14.98), budget_low=0.0, budget_high=20.0,
                                    fits=True, over_by=0.0)
    assert budget_text(summary) == '✅ Fits the budget (up to $20)'
    assert bundle_heading(1, summary) == 'Bundle 1 · 3 games · 💎 2 hidden gems'


def test_summary_below_the_range_still_fits_and_over_does_not():
    cheap = summarize(bundle(['1', '2', '3'], 20.0, 15.0, low=20.0, high=40.0), GAMES)
    assert cheap.fits and budget_text(cheap) == '✅ Fits the budget ($20–$40)'
    edge = summarize(bundle(['1', '2', '3'], 45.0, 40.005, low=20.0, high=40.0), GAMES)
    assert edge.fits  # within a cent of the edge
    over = summarize(bundle(['1', '2', '3'], 50.0, 45.5, low=20.0, high=40.0), GAMES)
    assert not over.fits and over.over_by == 5.5
    assert budget_text(over) == '⚠️ $5.50 over the budget ($20–$40)'
    assert bundle_heading(2, over) == 'Bundle 2 · 3 games · 💎 1 hidden gem'


def test_summary_with_no_saving_or_a_free_bundle():
    same = summarize(bundle(['1', '3', '9'], 10.0, 10.0), GAMES)
    assert same.saving == 0.0 and same.saving_share == 0.0 and same.gems == 0
    assert bundle_heading(3, same) == 'Bundle 3 · 3 games'
    free = summarize(bundle(['4', '4', '4'], 0.0, 0.0), GAMES)
    assert free.saving_share == 0.0 and free.fits


def test_markdown_safe_escapes_dollars():
    assert markdown_safe('$5.50 over the budget ($20–$40)') == r'\$5.50 over the budget (\$20–\$40)'


def test_money_and_budget_range():
    assert [money(v) for v in (20.0, 19.5, 4.99, 1234.5, 0.0)] == ['$20', '$19.50', '$4.99', '$1,234.50', '$0']
    summary = summarize(bundle(['1', '2', '3'], low=40.0, high=80.0), GAMES)
    assert budget_range(summary) == '$40–$80'


def test_every_mock_bundle_adds_up(tables):
    games = tables['games']
    for _, row in tables['bundles'].iterrows():
        table = bundle_table(row, games)
        assert not table['Game'].str.startswith('Unknown game').any()
        assert table['Price'].sum() == pytest.approx(row['list_total'], abs=0.011)
        summary = summarize(row, games)
        assert summary.fits and summary.saving >= 0 and summary.gems == int(table['Hidden gem'].sum())


# --- the page --------------------------------------------------------------------

def run_page(player=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(HOME, default_timeout=30)
    if player is not None:
        at.session_state[PLAYER_KEY] = player
    return at.switch_page(BUNDLES_PAGE).run()


def texts(elements):
    return ' '.join(e.value for e in elements)


def test_page_without_a_player_asks_for_one():
    at = run_page()
    assert not at.exception
    assert 'No player chosen' in texts(at.info)
    assert not at.dataframe


def test_page_for_an_unknown_player():
    at = run_page('u000000000000')
    assert not at.exception
    assert 'not in the data' in texts(at.warning)


def test_page_shows_one_card_per_bundle(tables):
    user_id = player_of_tier(tables, 'warm')
    expected = player_bundles(tables['bundles'], user_id, ALS_GEM)
    at = run_page(user_id)
    assert not at.exception
    assert not at.selectbox  # one model with bundles: no picker
    assert f'{len(expected)} bundle' in texts(at.markdown) and LABELS[ALS_GEM] in texts(at.markdown)
    assert len(at.dataframe) == len(expected)
    first = at.dataframe[0].value
    assert list(first.columns) == TABLE_COLUMNS and len(first) == len(expected['item_ids'].iat[0])
    assert pd.api.types.is_float_dtype(first['Price'])
    column = json.loads(at.dataframe[0].proto.columns)
    assert column['Price']['type_config'] == {'type': 'number', 'format': '$%.2f'}
    assert column['Hidden gem']['label'] == '💎 Gem' and column['Hidden gem']['type_config']['type'] == 'checkbox'
    summary = summarize(expected.iloc[0], tables['games'])
    metrics = {m.label: m.value for m in at.metric[:3]}
    assert metrics == {'List total': money(summary.list_total), 'Bundle price': money(summary.bundle_price),
                       'You save': f'{money(summary.saving)} ({summary.saving_share:.0%})'}
    assert markdown_safe(budget_text(summary)) in texts(at.markdown)
    assert not at.info and not at.warning


@pytest.mark.parametrize('tier', ['no_games', 'unplayed_library'])
def test_page_for_a_player_without_bundles(tables, tier):
    at = run_page(player_of_tier(tables, tier, with_bundles=False))
    assert not at.exception
    assert 'No bundles for this player' in texts(at.warning)
    assert not at.dataframe


def write_with_bundles(tmp_path, monkeypatch, frame, models=None):
    """Mock data with another bundles (and optionally models) table."""
    write_mock_data(tmp_path)
    for name, table in [('bundles', frame), ('models', models)]:
        if table is not None:
            pq.write_table(pa.Table.from_pandas(table, schema=contract.arrow_schema(name), preserve_index=False),
                           tmp_path / f'{name}.parquet')
    monkeypatch.setenv(settings.DATA_DIR_ENV, str(tmp_path))


def test_page_before_bundles_exist(tmp_path, monkeypatch, tables):
    write_with_bundles(tmp_path, monkeypatch, tables['bundles'].iloc[0:0])
    at = run_page(player_of_tier(tables, 'warm'))
    assert not at.exception
    assert 'Bundles not produced yet' in texts(at.info)
    assert not at.dataframe and not at.selectbox


@pytest.fixture
def two_models(tmp_path, monkeypatch, tables):
    """Bundles from the blend (the default) for every player who has gem bundles, except one warm player."""
    gem = tables['bundles']
    only_gem = player_of_tier(tables, 'warm')
    blend = gem[gem['user_id'] != only_gem].assign(model=BLEND)
    write_with_bundles(tmp_path, monkeypatch, pd.concat([gem, blend], ignore_index=True))
    return only_gem


def test_page_picker_preselects_the_default(two_models, tables):
    choices = bundle_choices(tables['models'], tables['bundles'].assign(model=BLEND).pipe(
        lambda b: pd.concat([tables['bundles'], b])))
    at = run_page(player_of_tier(tables, 'medium'))
    assert not at.exception
    picker = at.selectbox[0]
    assert picker.value == BLEND and picker.options == [LABELS[m] for m in choices.names]
    assert LABELS[BLEND] in texts(at.markdown)
    at = picker.select_index(choices.names.index(ALS_GEM)).run()
    assert not at.exception and LABELS[ALS_GEM] in texts(at.markdown) and not at.info


def test_page_falls_back_when_the_model_has_no_bundles(two_models):
    at = run_page(two_models)
    assert not at.exception
    assert at.selectbox[0].value == BLEND
    assert 'has no bundles for this player' in texts(at.info)
    assert LABELS[ALS_GEM] in texts(at.markdown) and at.dataframe


def test_page_without_models_uses_model_names(tmp_path, monkeypatch, tables):
    write_with_bundles(tmp_path, monkeypatch, tables['bundles'], models=tables['models'].iloc[0:0])
    at = run_page(player_of_tier(tables, 'warm'))
    assert not at.exception
    assert f'from {ALS_GEM}' in texts(at.markdown) and at.dataframe
