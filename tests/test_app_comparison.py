"""Model comparison logic (app/comparison.py) on small frames and the mock data, and the Model comparison page
in Streamlit's AppTest."""
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from app import contract, settings
from app.comparison import (ACCURACY_COLUMNS, BEYOND_COLUMNS, HEADLINE_COLUMNS, accuracy_table, beyond_table,
                            bundle_comparison, headline_split, headline_table,
                            key_findings, model_order, options)
from app.contract import ALL_PLAYERS
from app.make_mock_data import write_mock_data

HOME = str(settings.ROOT / 'app' / 'Home.py')
COMPARISON_PAGE = 'pages/4_Model_comparison.py'  # relative to Home.py


@pytest.fixture(scope='module')
def tables():
    return {name: contract.read_table(settings.MOCK_DATA_DIR, name) for name in contract.TABLES}


@pytest.fixture(scope='module')
def run(tables):
    return contract.run_settings(tables['run_settings'])


def metric_row(model, split='validation', k=20, answer_set='all', group=ALL_PLAYERS, answers=10, hit=0.5,
               ndcg=0.3, coverage=0.1, shares=(0.7, 0.2, 0.1), novelty=3.0):
    return {'model': model, 'split': split, 'k': k, 'answer_set': answer_set, 'eval_group': group,
            'answers': answers, 'hit_rate': hit, 'ndcg': ndcg, 'catalog_coverage': coverage,
            'popular_share': shares[0], 'mid_share': shares[1], 'little_known_share': shares[2],
            'novelty_bits': novelty}


MODELS = pd.DataFrame({'model': ['pop', 'als'], 'label': ['Popular', 'ALS'], 'is_default': [False, True],
                       'position': [1, 2]})


# --- options and model order -----------------------------------------------------

def test_options_follow_contract_and_run_order():
    metrics = pd.DataFrame([metric_row('pop', split='test', k=50, answer_set='strong', group='20+'),
                            metric_row('pop', k=10, answer_set='all', group='3-9'),
                            metric_row('pop', k=20, answer_set='bundle', group=ALL_PLAYERS)])
    opts = options(metrics, ('3-9', '10-19', '20+'))
    assert opts.splits == ['validation', 'test']
    assert opts.ks == [10, 20, 50]
    assert opts.answer_sets == ['all', 'bundle', 'strong']
    assert opts.eval_groups == [ALL_PLAYERS, '3-9', '20+']
    assert opts.default(opts.ks, 20) == 1 and opts.default(opts.ks, 5) == 0


def test_options_of_the_mock_metrics(tables, run):
    opts = options(tables['metrics'], run.eval_groups)
    assert opts.splits == ['validation', 'test']
    assert opts.eval_groups == [ALL_PLAYERS, *run.eval_groups]
    assert 20 in opts.ks and opts.answer_sets == list(contract.ANSWER_SETS)


def test_model_order_uses_positions_and_labels():
    metrics = pd.DataFrame([metric_row('als'), metric_row('pop'), metric_row('zzz_extra')])
    names, labels = model_order(MODELS, metrics)
    assert names == ['pop', 'als', 'zzz_extra']
    assert labels == {'pop': 'Popular', 'als': 'ALS', 'zzz_extra': 'zzz_extra'}


def test_model_order_without_models():
    names, labels = model_order(MODELS.iloc[0:0], pd.DataFrame([metric_row('b'), metric_row('a')]))
    assert names == ['a', 'b'] and labels == {'a': 'a', 'b': 'b'}


# --- tables ----------------------------------------------------------------------

METRICS = pd.DataFrame([
    metric_row('als', hit=0.4, ndcg=0.2),
    metric_row('pop', hit=0.3, ndcg=0.1, shares=(0.9, 0.1, 0.0), novelty=2.0),
    metric_row('als', answer_set='strong', hit=0.6, ndcg=0.4),
    metric_row('als', group='3-9', answers=0, hit=None, ndcg=None),
    metric_row('als', k=10, hit=0.2, ndcg=0.1),
    metric_row('als', split='test', hit=0.38, ndcg=0.19),
])


def test_accuracy_table_picks_one_cell_per_model_in_order():
    names, labels = model_order(MODELS, METRICS)
    table = accuracy_table(METRICS, names, labels, 'validation', 20, 'all', ALL_PLAYERS)
    assert list(table.columns) == ACCURACY_COLUMNS
    assert table.to_dict('list') == {'Model': ['Popular', 'ALS'], 'Hit rate': [0.3, 0.4], 'NDCG': [0.1, 0.2],
                                     'Answers': [10, 10]}
    assert accuracy_table(METRICS, names, labels, 'validation', 20, 'strong', ALL_PLAYERS)['Hit rate'].tolist() == [0.6]
    assert accuracy_table(METRICS, names, labels, 'test', 20, 'all', ALL_PLAYERS)['Hit rate'].tolist() == [0.38]


def test_accuracy_table_keeps_empty_groups_as_null():
    names, labels = model_order(MODELS, METRICS)
    table = accuracy_table(METRICS, names, labels, 'validation', 20, 'all', '3-9')
    assert table['Answers'].tolist() == [0] and table['Hit rate'].isna().all()


def test_beyond_table_has_one_row_per_model():
    names, labels = model_order(MODELS, METRICS)
    table = beyond_table(METRICS, names, labels, 'validation', 20)
    assert list(table.columns) == BEYOND_COLUMNS
    assert table['Model'].tolist() == ['Popular', 'ALS']
    assert table['Popular'].tolist() == [0.9, 0.7] and table['Little-known'].tolist() == [0.0, 0.1]
    assert table['Novelty (bits)'].tolist() == [2.0, 3.0]


def test_beyond_table_reads_all_players_rows_only():
    metrics = pd.DataFrame([metric_row('pop', group='3-9', coverage=0.5),
                            metric_row('als', coverage=None, shares=(None, None, None), novelty=None)])
    names, labels = model_order(MODELS, metrics)
    assert beyond_table(metrics, names, labels, 'validation', 20).empty


def test_tables_of_the_mock_metrics(tables, run):
    names, labels = model_order(tables['models'], tables['metrics'])
    for group in options(tables['metrics'], run.eval_groups).eval_groups:
        table = accuracy_table(tables['metrics'], names, labels, 'test', 20, 'all', group)
        assert table['Model'].tolist() == [labels[n] for n in names]
    beyond = beyond_table(tables['metrics'], names, labels, 'validation', 20)
    assert len(beyond) == len(names)
    assert (beyond[['Popular', 'Mid', 'Little-known']].sum(axis=1) - 1).abs().max() < 1e-6


# --- the page --------------------------------------------------------------------

def run_page():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(HOME, default_timeout=30)
    return at.switch_page(COMPARISON_PAGE).run()


def texts(elements):
    return ' '.join(e.value for e in elements)


def test_page_defaults_to_validation_k20_all_players(tables):
    at = run_page()
    assert not at.exception
    assert at.radio[0].value == 'validation' and at.radio[1].value == ALL_PLAYERS
    assert at.selectbox[0].value == 20 and at.selectbox[1].value == 'all'
    accuracy, beyond = at.dataframe[1].value, at.dataframe[2].value  # 0 is the bundle comparison
    assert list(accuracy.columns) == ACCURACY_COLUMNS and len(accuracy) == len(tables['models'])
    assert accuracy['Model'].iloc[-1] == 'Blend (final)'
    assert list(beyond.columns) == BEYOND_COLUMNS and len(beyond) == len(tables['models'])


def test_page_switches_to_test_and_a_group(tables, run):
    at = run_page()
    at.radio[0].set_value('test').run()
    at.radio[1].set_value(run.eval_groups[0]).run()
    assert not at.exception
    names, labels = model_order(tables['models'], tables['metrics'])
    expected = accuracy_table(tables['metrics'], names, labels, 'test', 20, 'all', run.eval_groups[0])
    assert at.dataframe[1].value['Hit rate'].tolist() == pytest.approx(expected['Hit rate'].tolist())


@pytest.fixture
def edited_metrics(tmp_path, monkeypatch, tables):
    """Mock data whose metrics keep validation only, or nothing (set by the test)."""
    write_mock_data(tmp_path)
    monkeypatch.setenv(settings.DATA_DIR_ENV, str(tmp_path))

    def write(frame):
        pq.write_table(pa.Table.from_pandas(frame, schema=contract.arrow_schema('metrics'), preserve_index=False),
                       tmp_path / 'metrics.parquet')
    return write


def test_page_without_test_results(edited_metrics, tables):
    metrics = tables['metrics']
    edited_metrics(metrics[metrics['split'] == 'validation'])
    at = run_page()
    assert not at.exception
    assert at.radio[0].options == ['Validation']
    assert 'No test results' in texts(at.caption)


def test_page_without_metrics(edited_metrics, tables):
    edited_metrics(tables['metrics'].iloc[0:0])
    at = run_page()
    assert not at.exception
    assert 'no evaluation results' in texts(at.info)
    assert not at.dataframe


# --- headline results and bundles ---------------------------------------------------

def headline(rows):
    return pd.DataFrame(rows, columns=HEADLINE_COLUMNS)


HEADLINE = headline([
    ['global_popularity', 'Popular', 0.27, 0.0, 0.02, 0.0],
    ['als', 'ALS', 0.38, 0.035, 0.14, 0.03],
    ['gem', 'ALS + gem', 0.36, 0.10, 0.23, 0.14],
])


def test_key_findings_come_from_the_numbers():
    found = key_findings(HEADLINE, 'als')
    assert [(head, value) for head, value, _ in found] == [
        ('Most accurate', 'ALS'), ('Best at discovery', 'ALS + gem'), ('Used for Recommended Games', 'ALS')]
    assert found[0][2] == 'Its top 20 lists contain 38.0% of the hidden games, against 27.0% for Popular.'
    assert '10.0% of the less popular hidden games, against 0.0% for Popular' in found[1][2]
    assert found[2][2] == 'It finds 38.0% of all hidden games and 3.5% of the less popular ones.'


def test_key_findings_without_a_baseline_default_or_discovery_numbers():
    table = HEADLINE.iloc[1:].assign(**{'Less popular hit rate': float('nan')})
    found = key_findings(table, None)
    assert [head for head, _, _ in found] == ['Most accurate']
    assert found[0][2].endswith('of the hidden games.')
    popular_best = key_findings(HEADLINE.assign(**{'Hit rate': [0.5, 0.3, 0.2]}), None)
    assert popular_best[0][1] == 'Popular' and 'against' not in popular_best[0][2]


def test_headline_table_uses_all_players_and_the_test_split(tables):
    metrics = tables['metrics']
    names, labels = model_order(tables['models'], metrics)
    assert headline_split(metrics) == 'test'
    assert headline_split(metrics[metrics['split'] == 'validation']) == 'validation'
    table = headline_table(metrics, names, labels, 'test')
    assert table['model'].tolist() == names and list(table.columns) == HEADLINE_COLUMNS
    expected = accuracy_table(metrics, names, labels, 'test', 20, 'less_popular', ALL_PLAYERS)
    assert table['Less popular hit rate'].tolist() == pytest.approx(expected['Hit rate'].tolist(), nan_ok=True)


def test_bundle_comparison_counts_bundles_not_rows():
    bundles = pd.DataFrame({
        'user_id': ['u1'] * 6 + ['u2'] * 3, 'model': ['m'] * 9, 'bundle_rank': [1] * 3 + [2] * 3 + [1] * 3,
        'item_id': list('abc') + list('ade') + list('abc'), 'bundle_price': [10.0] * 3 + [30.0] * 3 + [20.0] * 3,
        'budget_widened': [False] * 3 + [True] * 3 + [False] * 3, 'bundle_reason': ['r'] * 3 + [None] * 6})
    games = pd.DataFrame({'item_id': list('abcde'), 'popularity_band': ['popular', 'mid', 'niche', 'mid', 'popular']})
    row = bundle_comparison(bundles, games, ['other', 'm'], {'m': 'M', 'other': 'O'}, players=4).to_dict('records')
    assert row == [{'Model': 'M', 'Players with bundles': 0.5, 'Bundles': 3, 'Within budget': 0.667,
                    'Median price': 20.0, 'Different games': 5, 'Lesser-known games': 0.556,
                    'With a co-play reason': 0.333}]
    assert bundle_comparison(bundles.iloc[0:0], games, ['m'], {'m': 'M'}, 4).empty


def test_page_says_what_it_is_for_and_charts_the_headline():
    at = run_page()
    page = ' '.join(h.proto.body for h in at.get('html'))
    assert 'Relative hit rate' in page and 'Lesser-known hit rate' in page
    assert len(at.get('vega_lite_chart')) == 5
    assert at.dataframe[0].value['Model'].tolist()  # bundles
    assert 'have not been tested' in texts(at.caption)
