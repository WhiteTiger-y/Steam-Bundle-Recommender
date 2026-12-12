"""Bundles logic (app/bundles.py) on small frames and the mock data, and the Bundles page in Streamlit's AppTest.

The bundles table has one row per bundle game (Track A's format, docs/data_contract.md).
"""
from html import escape

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app import contract, settings
from app.bundles import (DISCOUNT_NOTE, FALLBACK_BUNDLE_MODEL, GEM_BANDS, PREFERRED_BUNDLE_MODEL, TABLE_COLUMNS,
                         budget_range, budget_source_text, budget_text, bundle_choices, bundle_heading, bundle_table,
                         bundles_to_show, discount_text, fallback_message, gem_flags, markdown_safe, money,
                         player_bundles, split_bundles, summarize)
from app.data import PLAYER_KEY
from app.make_mock_data import ALS_GEM, LABELS, POP, write_mock_data

HOME = str(settings.ROOT / 'app' / 'Home.py')
BUNDLES_PAGE = 'pages/5_Bundles.py'  # relative to Home.py


def test_the_page_defaults_follow_track_a():
    assert PREFERRED_BUNDLE_MODEL == ALS_GEM and FALLBACK_BUNDLE_MODEL == POP


@pytest.fixture(scope='module')
def tables():
    return {name: contract.read_table(settings.MOCK_DATA_DIR, name) for name in contract.TABLES}


def players_with(tables, gem, pop, als_list=None, tier=None):
    """Mock players with (True) or without (False) gem / popularity bundles and an ALS + gem list."""
    bundles, recs, profile = tables['bundles'], tables['recommendations'], tables['player_profile']
    has = {model: set(bundles.loc[bundles['model'] == model, 'user_id']) for model in [ALS_GEM, POP]}
    listed = set(recs.loc[recs['model'] == ALS_GEM, 'user_id'])
    found = [u for u, t in zip(profile['user_id'], profile['user_tier'])
             if (u in has[ALS_GEM]) == gem and (u in has[POP]) == pop
             and (als_list is None or (u in listed) == als_list) and (tier is None or t == tier)]
    if not found:
        raise LookupError('no such player in the mock data')
    return found


# --- small frames ------------------------------------------------------------------

PRICES = {'1': 9.99, '2': 4.99, '3': 5.0, '4': 0.0, '5': 19.99, '6': 2.99, '9': 7.5}


def make_bundles(specs):
    """specs: dicts with user, model, rank, items and optional low, high, source, widened, reason, discount."""
    rows = []
    for spec in specs:
        total = round(sum(PRICES[i] for i in spec['items']), 2)
        discount = spec.get('discount', 0.25)
        for position, item in enumerate(spec['items'], start=1):
            rows.append({'user_id': spec['user'], 'model': spec['model'], 'bundle_rank': spec['rank'],
                         'position': position, 'item_id': item, 'list_price': PRICES[item],
                         'reason_type': 'similar_players' if position == 1 else 'hidden_gem', 'because_item_id': None,
                         'reason_text': f'Reason {item}', 'list_total': total,
                         'bundle_price': spec.get('price', round(total * (1 - discount), 2)), 'discount': discount,
                         'budget_low': spec.get('low', 0.0), 'budget_high': spec.get('high', 40.0),
                         'budget_source': spec.get('source', 'own_library'),
                         'budget_widened': spec.get('widened', False), 'bundle_reason': spec.get('reason')})
    return pd.DataFrame(rows)


MODELS = pd.DataFrame({'model': [POP, 'als', ALS_GEM, 'blend'], 'label': ['Popular', 'ALS', 'ALS + gem', 'Blend'],
                       'is_default': [False, False, False, True], 'position': [1, 2, 3, 4]})
BUNDLES = make_bundles([
    {'user': 'u1', 'model': ALS_GEM, 'rank': 2, 'items': ['5', '6', '9']},
    {'user': 'u1', 'model': ALS_GEM, 'rank': 1, 'items': ['1', '2', '3', '4']},
    {'user': 'u1', 'model': POP, 'rank': 1, 'items': ['1', '2', '4']},
    {'user': 'u1', 'model': 'als', 'rank': 1, 'items': ['1', '2', '6']},
    {'user': 'u2', 'model': POP, 'rank': 1, 'items': ['1', '2', '4']},
    {'user': 'u2', 'model': 'als', 'rank': 1, 'items': ['5', '2', '4']},
])


# --- the model picker ------------------------------------------------------------

def test_choices_list_models_with_bundles_and_prefer_the_gem_model():
    choices = bundle_choices(MODELS, BUNDLES)
    assert choices.names == [POP, 'als', ALS_GEM]
    assert choices.labels == {POP: 'Popular', 'als': 'ALS', ALS_GEM: 'ALS + gem'}
    assert choices.default == ALS_GEM and choices.index_of_default() == 2


def test_choices_without_the_gem_model_use_the_models_default_or_the_first():
    no_gem = BUNDLES[BUNDLES['model'] != ALS_GEM]
    assert bundle_choices(MODELS, no_gem).default == POP                   # the default (blend) has none
    with_blend = pd.concat([no_gem, no_gem.iloc[:3].assign(model='blend')], ignore_index=True)
    assert bundle_choices(MODELS, with_blend).default == 'blend'


def test_choices_without_models_or_bundles():
    choices = bundle_choices(MODELS.iloc[0:0], BUNDLES)
    assert choices.names == sorted({POP, 'als', ALS_GEM}) and choices.labels['als'] == 'als'
    assert choices.default == ALS_GEM
    assert bundle_choices(MODELS, BUNDLES.iloc[0:0]) is None


def test_mock_choices(tables):
    choices = bundle_choices(tables['models'], tables['bundles'])
    assert choices.names == [POP, ALS_GEM] and choices.default == ALS_GEM
    assert choices.labels == {POP: LABELS[POP], ALS_GEM: LABELS[ALS_GEM]}


# --- a player's bundles and the fallback -----------------------------------------

def test_player_bundles_in_rank_and_position_order():
    rows = player_bundles(BUNDLES, 'u1', ALS_GEM)
    assert rows['bundle_rank'].tolist() == [1, 1, 1, 1, 2, 2, 2]
    assert [b['item_id'].tolist() for b in split_bundles(rows)] == [['1', '2', '3', '4'], ['5', '6', '9']]
    assert player_bundles(BUNDLES, 'u2', ALS_GEM).empty


def test_bundles_to_show_the_chosen_model():
    choices = bundle_choices(MODELS, BUNDLES)
    shown = bundles_to_show(BUNDLES, 'u1', ALS_GEM, choices)
    assert (shown.model, shown.fell_back, len(shown.bundles)) == (ALS_GEM, False, 2)


def test_bundles_to_show_falls_back_to_popularity_first():
    choices = bundle_choices(MODELS, BUNDLES)
    shown = bundles_to_show(BUNDLES, 'u2', ALS_GEM, choices)               # 'als' has bundles too
    assert (shown.model, shown.fell_back, len(shown.bundles)) == (POP, True, 1)
    only_als = BUNDLES[~((BUNDLES['user_id'] == 'u2') & (BUNDLES['model'] == POP))]
    assert bundles_to_show(only_als, 'u2', ALS_GEM, choices).model == 'als'


def test_bundles_to_show_for_a_player_without_bundles():
    shown = bundles_to_show(BUNDLES, 'u3', ALS_GEM, bundle_choices(MODELS, BUNDLES))
    assert shown.rows.empty and shown.bundles == [] and not shown.fell_back and shown.model == ALS_GEM


def test_fallback_messages():
    choices = bundle_choices(MODELS, BUNDLES)
    assert fallback_message(choices, ALS_GEM, POP, has_list=False) == (
        '**ALS + gem** needs at least one game the player liked in training, so these bundles come from '
        '**Popular**.')
    assert fallback_message(choices, ALS_GEM, POP, has_list=True) == (
        '**ALS + gem** has no bundles for this player, so these come from **Popular**.')


# --- one bundle: games table and summary -----------------------------------------

GAMES = pd.DataFrame({
    'item_id': ['1', '2', '3', '4', '5', '6'],
    'name': ['Big Hit', 'Small Gem', None, 'Free Mid', 'Star', 'Tiny'],
    'genres_clean': [['Action'], ['RPG', 'Indie'], [], ['Casual'], ['Racing'], ['Puzzle']],
    'popularity_band': ['popular', 'niche', 'popular', 'mid', 'popular', 'mid'],
})


def one(items, **spec):
    return make_bundles([{'user': 'u1', 'model': ALS_GEM, 'rank': 1, 'items': items, **spec}])


def test_gem_flags_use_the_lesser_known_bands():
    assert GEM_BANDS == ('mid', 'niche')
    assert gem_flags(['1', '2', '4', '9'], GAMES) == [False, True, True, False]


def test_bundle_table_marks_the_anchor_and_keeps_numeric_prices():
    table = bundle_table(one(['1', '2', '3', '4', '9']).iloc[::-1], GAMES)  # rows out of order: position decides
    assert list(table.columns) == TABLE_COLUMNS
    assert table.drop(columns='Price').to_dict('list') == {
        'Game': ['Big Hit', 'Small Gem', 'Unknown game (3)', 'Free Mid', 'Unknown game (9)'],
        'Anchor': [True, False, False, False, False],
        'Hidden gem': [False, True, False, True, False],
        'Genres': ['Action', 'RPG, Indie', '–', 'Casual', '–'],
        'Why': ['Reason 1', 'Reason 2', 'Reason 3', 'Reason 4', 'Reason 9'],
    }
    assert table['Price'].dtype == float and table['Price'].tolist() == [9.99, 4.99, 5.0, 0.0, 7.5]


def test_summary_of_a_bundle_inside_the_budget():
    summary = summarize(one(['1', '2', '4'], low=10.0, high=20.0), GAMES)
    assert (summary.games, summary.gems, summary.list_total, summary.bundle_price) == (3, 2, 14.98, 11.23)
    assert summary.saving == 3.75 and summary.discount == 0.25 and summary.fits and not summary.widened
    assert summary.over_by == summary.under_by == 0.0 and summary.bundle_reason is None
    assert budget_text(summary) == '✅ Fits the budget ($10–$20)'
    assert budget_source_text(summary) == 'Budget estimated from your library'
    assert discount_text(summary) == '🏷️ 25% bundle discount'
    assert bundle_heading(1, summary) == 'Bundle 1 · 3 games · 💎 2 hidden gems'


def test_summary_within_a_cent_of_the_band_fits():
    assert summarize(one(['1', '2', '4'], low=10.0, high=11.22), GAMES).fits


def test_widened_budgets_say_so():
    over = summarize(one(['1', '5', '6'], low=10.0, high=20.0, widened=True), GAMES)   # 32.97 -> 24.73
    assert not over.fits and over.over_by == 4.73
    assert budget_text(over) == '⚠️ Budget widened to find a bundle: $4.73 over the budget ($10–$20)'
    under = summarize(one(['1', '2', '4'], low=20.0, high=40.0, widened=True), GAMES)  # 11.23
    assert under.fits and under.under_by == 8.77
    assert budget_text(under) == 'ℹ️ Budget widened to find a bundle: $8.77 below the budget ($20–$40)'
    inside = summarize(one(['1', '2', '4'], low=10.0, high=20.0, widened=True), GAMES)
    assert budget_text(inside) == '✅ Fits the budget ($10–$20); the budget was widened while building it'


def test_summary_of_a_typical_player_budget_with_a_reason():
    summary = summarize(one(['1', '3', '9'], source='all_players', reason='Players who play A also play B.',
                            discount=0.2), GAMES)
    assert summary.gems == 0 and summary.bundle_reason == 'Players who play A also play B.'
    assert budget_source_text(summary) == ('Typical player budget (too few paid games in your library to '
                                           'estimate one)')
    assert discount_text(summary) == '🏷️ 20% bundle discount'
    assert bundle_heading(3, summary) == 'Bundle 3 · 3 games'


def test_markdown_safe_escapes_dollars_and_markdown():
    assert markdown_safe('$5.50 over the budget ($20–$40)') == r'\$5.50 over the budget (\$20–\$40)'
    assert markdown_safe('Players who play *Nier_Automata* [2]') == r'Players who play \*Nier\_Automata\* \[2\]'


def test_money_and_budget_range():
    assert [money(v) for v in (20.0, 19.5, 4.99, 1234.5, 0.0)] == ['$20', '$19.50', '$4.99', '$1,234.50', '$0']
    assert budget_range(summarize(one(['1', '2', '3'], low=40.0, high=80.0), GAMES)) == '$40–$80'
    assert budget_range(summarize(one(['1', '2', '3'], low=0.0, high=80.0), GAMES)) == 'up to $80'


def test_every_mock_bundle_adds_up(tables):
    games = tables['games']
    for bundle in split_bundles(tables['bundles'].assign(
            bundle_rank=tables['bundles'].groupby(['user_id', 'model', 'bundle_rank']).ngroup())):
        table = bundle_table(bundle, games)
        assert not table['Game'].str.startswith('Unknown game').any()
        assert table['Anchor'].tolist() == [True] + [False] * (len(table) - 1)
        summary = summarize(bundle, games)
        assert table['Price'].sum() == pytest.approx(summary.list_total, abs=0.011)
        assert (summary.fits and not summary.under_by) or summary.widened
        assert summary.gems == int(table['Hidden gem'].sum())


# --- the page --------------------------------------------------------------------

def run_page(player=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(HOME, default_timeout=30)
    if player is not None:
        at.session_state[PLAYER_KEY] = player
    return at.switch_page(BUNDLES_PAGE).run()


def texts(elements):
    return ' '.join(e.value for e in elements)


def html(at):
    """The text of every st.html block on the page."""
    return ' '.join(h.proto.body for h in at.get('html'))


def cards(at):
    return html(at).count('class="sb-card"')


def test_page_without_a_player_asks_for_one():
    at = run_page()
    assert not at.exception
    assert 'No player chosen' in texts(at.info)
    assert not cards(at)


def test_page_for_an_unknown_player():
    at = run_page('u000000000000')
    assert not at.exception
    assert 'not in the data' in texts(at.warning)


def test_page_shows_one_card_per_gem_bundle(tables):
    user_id = players_with(tables, gem=True, pop=True, tier='warm')[0]
    expected = split_bundles(player_bundles(tables['bundles'], user_id, ALS_GEM))
    at = run_page(user_id)
    assert not at.exception
    picker = at.selectbox[0]
    assert picker.value == ALS_GEM and picker.options == [LABELS[POP], LABELS[ALS_GEM]]
    assert f'{len(expected)} bundle' in texts(at.markdown) and f'from {LABELS[ALS_GEM]}' in texts(at.markdown)
    assert cards(at) == len(expected)
    page = html(at)
    assert page.count('class="sb-row"') == sum(len(b) for b in expected)
    assert page.count('sb-anchor"') == len(expected)  # one anchor per bundle
    for bundle in expected:
        summary = summarize(bundle, tables['games'])
        assert f'{summary.discount:.0%}' in page and f'${summary.bundle_price:,.2f}' in page
        assert f'${summary.list_total:,.2f}' in page and f'You save {money(summary.saving)}' in page
        assert budget_text(summary).split(' ', 1)[1] in page and budget_source_text(summary) in page
    assert DISCOUNT_NOTE in texts(at.caption)
    assert not at.info and not at.warning


def test_page_shows_the_bundle_reason_only_when_there_is_one(tables):
    bundles = tables['bundles']
    gem = bundles[bundles['model'] == ALS_GEM]
    with_reason = gem.groupby('user_id')['bundle_reason'].agg(lambda s: s.notna().any())
    at = run_page(with_reason[with_reason].index[0])
    assert not at.exception
    shown = gem[gem['user_id'] == with_reason[with_reason].index[0]].drop_duplicates('bundle_rank')
    assert html(at).count('Why these go together') == shown['bundle_reason'].notna().sum() >= 1
    assert escape(shown['bundle_reason'].dropna().iat[0]) in html(at)
    at = run_page(with_reason[~with_reason].index[0])
    assert not at.exception and 'Why these go together' not in html(at)


def test_page_shows_a_widened_budget(tables):
    bundles = tables['bundles']
    widened = bundles.loc[(bundles['model'] == ALS_GEM) & bundles['budget_widened'], 'user_id'].iat[0]
    at = run_page(widened)
    assert not at.exception
    assert 'udget w' in html(at) and 'widened' in html(at)


@pytest.mark.parametrize('tier', ['no_games', 'unplayed_library', 'cold'])
def test_page_falls_back_to_popularity_without_an_als_list(tables, tier):
    at = run_page(players_with(tables, gem=False, pop=True, als_list=False, tier=tier)[0])
    assert not at.exception
    assert at.selectbox[0].value == ALS_GEM
    assert 'needs at least one game the player liked in training' in texts(at.info)
    assert f'from {LABELS[POP]}' in texts(at.markdown) and cards(at)


def test_page_for_a_player_without_bundles(tables):
    at = run_page(players_with(tables, gem=False, pop=False)[0])
    assert not at.exception
    assert 'No bundles for this player' in texts(at.warning)
    assert not cards(at)


def test_page_picker_switches_to_popularity(tables):
    at = run_page(players_with(tables, gem=True, pop=True)[0])
    at = at.selectbox[0].select(POP).run()
    assert not at.exception and f'from {LABELS[POP]}' in texts(at.markdown) and not at.info


def write_with(tmp_path, monkeypatch, bundles=None, models=None):
    """Mock data with another bundles (and optionally models) table."""
    write_mock_data(tmp_path)
    for name, table in [('bundles', bundles), ('models', models)]:
        if table is not None:
            pq.write_table(pa.Table.from_pandas(table, schema=contract.arrow_schema(name), preserve_index=False),
                           tmp_path / f'{name}.parquet')
    monkeypatch.setenv(settings.DATA_DIR_ENV, str(tmp_path))


def test_page_falls_back_with_a_neutral_note_when_the_list_exists(tmp_path, monkeypatch, tables):
    """A player with an ALS + gem list but no gem bundle (too few priced lesser-known games, say)."""
    bundles = tables['bundles']
    user_id = players_with(tables, gem=True, pop=True, als_list=True)[0]
    write_with(tmp_path, monkeypatch, bundles[~((bundles['user_id'] == user_id) & (bundles['model'] == ALS_GEM))])
    at = run_page(user_id)
    assert not at.exception
    assert 'has no bundles for this player, so these come from' in texts(at.info)
    assert f'from {LABELS[POP]}' in texts(at.markdown) and cards(at)


def test_page_before_bundles_exist(tmp_path, monkeypatch, tables):
    write_with(tmp_path, monkeypatch, tables['bundles'].iloc[0:0])
    at = run_page(players_with(tables, gem=True, pop=True)[0])
    assert not at.exception
    assert 'Bundles not produced yet' in texts(at.info)
    assert not cards(at) and not at.selectbox


def test_page_without_models_uses_model_names(tmp_path, monkeypatch, tables):
    write_with(tmp_path, monkeypatch, models=tables['models'].iloc[0:0])
    at = run_page(players_with(tables, gem=True, pop=True)[0])
    assert not at.exception
    assert f'from {ALS_GEM}' in texts(at.markdown) and cards(at)


def test_price_limit_filters_without_changing_estimated_budget(tables):
    at = run_page(players_with(tables, gem=True, pop=True, tier='warm')[0])
    original = cards(at)
    maximum = at.slider[0].value
    at.slider[0].set_value(0).run()
    assert not at.exception and not cards(at) and 'Raise it' in texts(at.info)
    at.slider[0].set_value(maximum).run()
    assert not at.exception and cards(at) == original > 0
