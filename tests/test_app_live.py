"""Looking up a Steam account: the Steam call, the live lists and bundles (app/live.py), and the Library box."""
import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('pyspark')  # the models import it; no Java is started here

from app import contract, live, live_model, settings  # noqa: E402
from app.data import LIVE_KEY, PLAYER_KEY  # noqa: E402
from app.make_mock_data import write_mock_data  # noqa: E402
from models import bundles  # noqa: E402

HOME = str(settings.ROOT / 'app' / 'Home.py')
STEAM_ID = '76561190000000001'
KEY = 'SECRET-KEY'


@pytest.fixture(scope='module')
def mock():
    return {name: contract.read_table(settings.MOCK_DATA_DIR, name) for name in contract.TABLES}


@pytest.fixture(scope='module')
def model(mock):
    """A small model over the mock games, with random factors."""
    games = mock['games'].assign(train_owners=mock['games']['train_players'])
    games['list_price'] = games['list_price'].where(games['can_price'])
    rng = np.random.default_rng(0)
    ids = games['item_id'].to_numpy(dtype=object)
    genres = sorted({g for found in games['genres_clean'] for g in found} - {'Free to Play'})
    run = contract.run_settings(mock['run_settings'])
    models = {'popularity': 'global_popularity', 'genre': 'genre_popularity', 'als': 'als_preference_weight_r64_a20',
              'als_gem': 'als_preference_weight_r64_a20_gem4', 'blend': 'blend_als_pop_K10'}
    assert set(models.values()) == set(mock['models']['model'])
    return live_model.LiveModel(
        settings={
            'run_id': run.run_id, 'als': {'reg_param': 0.05, 'alpha': 20}, 'gem_strength': 4, 'gem_k': 100,
            'blend_k_weight': 10, 'blend_depth': 200, 'discount': 0.25, 'default_budget': [39.0, 80.0], 'models': models,
            'config': {'preference_weights': {'both_playtime_signals': 0.7, 'long_playtime_relative_engagement': 0.4,
                                              'played_low_evidence': 0.15},
                       'engagement_percentile_cutoff': 0.6, 'long_playtime_threshold_minutes': 120,
                       'non_taste_genres': ['Free to Play'], 'genre_shrinkage': 10, 'genre_score_clip': [-1.0, 1.5],
                       'user_tier_edges': [5, 20], 'popularity_band_edges': [1, 20]}},
        item_ids=ids, item_vecs=np.abs(rng.normal(size=(len(ids), 8))).astype(np.float32),
        signals=pd.DataFrame({'item_id': ids, 'game_minutes': [np.array([10.0, 100.0, 1000.0])] * len(ids),
                              'typical_log': np.log1p(100.0)}),
        catalog=pd.DataFrame({'item_id': [*ids, '42'], 'game_group_id': [*ids, ids[0]]}),  # 42: a twin of game 0
        games=live_model.popularity_order(games),
        genres=pd.DataFrame({'genre': genres, 'population_share': 1 / len(genres), 'population_like_rate': 0.4}),
        rules=pd.DataFrame(columns=['antecedent_item_id', 'consequent_item_id', 'support', 'confidence', 'lift']))


def steam_games(model, n=12, minutes=300):
    """The first n paid mock games, a twin of game 0, and one game our data does not know."""
    paid = model.games[model.games['list_price'] > 0]['item_id'].head(n)
    return [{'item_id': i, 'item_name': 'x', 'playtime_forever': minutes} for i in paid] + [
        {'item_id': '2358720', 'item_name': 'A New Game', 'playtime_forever': minutes}]


# --- the Steam call -----------------------------------------------------------------

def opener_with(body, status=200):
    def opener(url, timeout=None):
        if status != 200:
            raise urllib.error.HTTPError(url, status, 'no', {}, None)
        return 200, json.dumps({'response': body}).encode()
    return opener


def test_fetch_library_accepts_an_id_or_a_link():
    body = {'game_count': 1, 'games': [{'appid': 620, 'name': 'Portal 2', 'playtime_forever': 90}]}
    for account in [STEAM_ID, f' https://steamcommunity.com/profiles/{STEAM_ID}/ ']:
        steam_id, games = live.fetch_library(account, KEY, opener_with(body))
        assert steam_id == STEAM_ID and games[0]['item_id'] == '620' and games[0]['playtime_forever'] == 90


@pytest.mark.parametrize('account, opener, message', [
    ('  ', None, 'Enter a Steam ID'),
    (STEAM_ID, opener_with({}), 'Game details'),
    ('nobody', opener_with({'success': 42}), 'No Steam account'),
    (STEAM_ID, opener_with({}, 403), 'refused the key'),
    ('a-name', opener_with({}, 403), 'refused the key'),
    ('a-name', opener_with({}, 500), 'HTTP 500'),
])
def test_fetch_errors_are_readable_and_never_show_the_key(account, opener, message):
    with pytest.raises(live.LiveError) as error:
        live.fetch_library(account, KEY, opener)
    assert message in str(error.value) and KEY not in str(error.value)


def test_fetch_without_internet():
    def opener(url, timeout=None):
        raise urllib.error.URLError(f'cannot open {url}')
    with pytest.raises(live.LiveError) as error:
        live.fetch_library('a-name', KEY, opener)
    assert 'Could not reach Steam' in str(error.value) and KEY not in str(error.value)


# --- lists, bundles and the tables ----------------------------------------------------

def test_a_live_account_follows_the_contract_and_the_bundle_rules(model):
    library = steam_games(model)
    account = live.live_account(model, STEAM_ID, library)
    tables = account.tables
    assert (account.owned, account.known, account.learned) == (13, 12, 12)
    assert STEAM_ID not in account.user_id and account.user_id == contract.anonymize_user_id(STEAM_ID)
    owned = {g['item_id'] for g in library}
    recs = tables['recommendations']
    assert set(recs['model']) == set(model.settings['models'].values()) and recs['rank'].max() <= live.TOP_K
    assert not owned & set(recs['item_id']) and not owned & set(tables['bundles']['item_id'])
    for _, bundle in tables['bundles'].groupby(['model', 'bundle_rank']):
        assert 3 <= len(bundle) <= 5
        price = bundles.bundle_price(round(bundle['list_price'].sum(), 2), 0.25)
        assert bundle['bundle_price'].iat[0] == pytest.approx(price)
        assert bundle['budget_source'].iat[0] == 'own_library'
    assert len(tables['bundles'])
    profile = tables['player_profile'].iloc[0]
    assert profile['user_tier'] == 'medium' and profile['library_owned_games'] == 13
    assert tables['games']['name'].tolist() == ['A New Game'] and not tables['games']['can_recommend'].any()


def test_twins_count_once(model):
    first = model.catalog['item_id'].iat[0]
    account = live.live_account(model, STEAM_ID, [
        {'item_id': first, 'item_name': '', 'playtime_forever': 10}, {'item_id': '42', 'item_name': '', 'playtime_forever': 5}])
    assert account.tables['player_library'][['item_id', 'playtime_min']].values.tolist() == [[first, 15]]


@pytest.mark.parametrize('games, tier', [
    ([], 'no_games'),
    ([{'item_id': '2358720', 'item_name': 'A New Game', 'playtime_forever': 500}], 'cold'),
])
def test_accounts_the_model_cannot_learn_from_get_popular_picks(model, games, tier):
    account = live.live_account(model, STEAM_ID, games)
    assert account.learned == 0 and 'popularity only' in account.message
    assert account.tables['player_profile']['user_tier'].iat[0] == tier
    assert set(account.tables['recommendations']['reason_type']) == {'popular'}
    assert set(account.tables['bundles']['model']) == {'global_popularity'}
    assert set(account.tables['bundles']['budget_source']) == {'all_players'}


# --- the box on the Library page --------------------------------------------------------

@pytest.fixture
def live_app(tmp_path, monkeypatch, mock, model):
    """The app on the mock tables marked as a full run, with the model folder, a key and a fake Steam."""
    data, folder = tmp_path / 'data', tmp_path / 'live'
    write_mock_data(data)
    run = mock['run_settings'].assign(mode='full')
    run.to_parquet(data / 'run_settings.parquet', index=False)
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pandas(run, schema=contract.arrow_schema('run_settings'), preserve_index=False),
                   data / 'run_settings.parquet')
    folder.mkdir()
    factors = pd.DataFrame({'item_id': model.item_ids, 'features': list(model.item_vecs.astype(float))})
    for name in live_model.TABLES:
        (factors if name == 'item_factors' else getattr(model, name)).to_parquet(folder / f'{name}.parquet', index=False)
    (folder / live_model.SETTINGS).write_text(json.dumps(model.settings))
    monkeypatch.setenv(settings.DATA_DIR_ENV, str(data))
    monkeypatch.setenv(settings.LIVE_DIR_ENV, str(folder))
    monkeypatch.setenv(settings.API_KEY_ENV, KEY)
    monkeypatch.setattr(live, 'fetch_library', lambda account, key: (STEAM_ID, steam_games(model)))


def open_library():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(HOME, default_timeout=60).switch_page('pages/1_Library.py').run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_the_account_shows_on_every_page_and_can_be_removed(live_app):
    before = open_library().switch_page('pages/4_Model_comparison.py').run().dataframe[0].value
    at = open_library()
    at.text_input[0].input('me')
    button(at, 'Load library').click().run()
    assert not at.exception and not at.error
    user_id = contract.anonymize_user_id(STEAM_ID)
    assert at.session_state[PLAYER_KEY] == user_id and 'Loaded 13 games' in at.success[0].value
    for page in sorted((settings.ROOT / 'app' / 'pages').glob('*.py')):
        at.switch_page(f'pages/{page.name}').run()
        assert not at.exception, page.name
        shown = ' '.join(h.proto.body for h in at.get('html'))
        assert KEY not in shown and STEAM_ID not in shown
        if page.name == '5_Bundles.py':
            assert 'class="sb-card"' in shown and f'{user_id} (Steam account)' in shown
        if page.name == '4_Model_comparison.py':  # the comparison stays about the export
            pd.testing.assert_frame_equal(at.dataframe[0].value, before)
    at.switch_page('pages/1_Library.py').run()
    button(at, 'Remove this account').click().run()
    assert not at.exception and LIVE_KEY not in at.session_state and at.session_state[PLAYER_KEY] is None


def test_errors_are_shown_and_keep_the_page_working(live_app, monkeypatch):
    def private(account, key):
        raise live.LiveError(live.PRIVATE)
    monkeypatch.setattr(live, 'fetch_library', private)
    at = open_library()
    button(at, 'Load library').click().run()
    assert not at.exception and 'hides its game details' in at.error[0].value and at.selectbox


@pytest.mark.parametrize('change, message', [('key', 'STEAM_API_KEY'), ('folder', 'app.live_model'), ('run', 'another run')])
def test_the_box_says_what_is_missing(live_app, monkeypatch, tmp_path, model, change, message):
    if change == 'key':
        monkeypatch.delenv(settings.API_KEY_ENV)
    elif change == 'folder':
        monkeypatch.setenv(settings.LIVE_DIR_ENV, str(tmp_path / 'none'))
    else:
        (tmp_path / 'live' / live_model.SETTINGS).write_text(json.dumps(dict(model.settings, run_id='other')))
    at = open_library()
    assert not at.exception and any(message in i.value for i in at.info) and not at.get('form')


def test_no_box_with_mock_data():
    at = open_library()
    assert not at.exception and not [b for b in at.button if b.label == 'Load library']
