"""2026 integration checks, with no network or private account data required."""
import json

import pandas as pd
import pytest

from app import live_model, settings
pytest.importorskip('pyspark')

from extra_data.catalog_2026 import catalog
from extra_data.train_live_2026 import split


def test_catalog_filters_products_and_keeps_unknown_prices(tmp_path):
    data = pd.DataFrame({
        'AppID': range(99000001, 99000006), 'Name': ['Example', 'Free', 'Unknown', 'Example DLC', 'Future'],
        'Categories': 'Single-player', 'Genres': ['RPG', 'Free To Play', 'Strategy', 'Action', 'RPG'],
        'Release date': ['Jan 1, 2022'] * 4 + ['Dec 15, 2026'], 'Header image': '', 'Tags': 'RPG,Action',
        'Initial price': [20, 0, 0, 0, 0], 'Price': [15, 0, 0, 5, 10]})
    path = tmp_path / 'catalog.csv'
    data.to_csv(path, index=False)
    _, games = catalog(path)
    assert games.name.tolist() == ['Example', 'Free', 'Unknown']
    assert games.list_price.tolist()[:2] == [20, 0]
    assert pd.isna(games.list_price.iloc[2])


def test_new_account_split():
    owned = pd.DataFrame([(str(u), str(i), i) for u in range(30) for i in range(6)],
                         columns=['user_id', 'item_id', 'playtime_min'])
    train, hidden = split(owned)
    assert hidden.user_id.is_unique and (hidden.playtime_min > 0).all()
    assert hidden.split.value_counts().to_dict() == {'validation': 3, 'test': 3}
    assert not set(train.user_id) & set(hidden.user_id)


def test_reject_mixed_files(tmp_path):
    (tmp_path / 'settings.json').write_text(json.dumps({
        'dataset': '2026', 'run_id': '2026-test', 'als': {'option': 'log_hours'}, 'files': {'item_factors': 'bad'}}))
    (tmp_path / 'item_factors.parquet').write_bytes(b'wrong run')
    with pytest.raises(ValueError, match='item_factors'):
        live_model.load(tmp_path)


@pytest.mark.skipif(not all((settings.ROOT / 'data' / d).is_dir() for d in ('app_live_2026', 'app_export')),
                    reason='Needs local export and 2026 package')
def test_post_2016_link_and_historical_comparison(monkeypatch):
    from app import live
    from app.data import LIVE_KEY
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv('STEAM_APP_DATA_DIR', 'data/app_export')
    monkeypatch.setenv('STEAM_APP_LIVE_DIR', 'data/app_live_2026')
    monkeypatch.setenv('STEAM_API_KEY', 'fake')
    owned = ['1245620', '1091500', '1086940', '2358720']
    games = [dict(item_id=i, item_name='Game', playtime_forever=500) for i in owned]
    monkeypatch.setattr(live, 'fetch_library', lambda text, key: ('76561190000000001', games))
    at = AppTest.from_file(str(settings.ROOT / 'app/Home.py'), default_timeout=30).run()
    at.switch_page('pages/1_Library.py').run()
    at.text_input[0].input('https://steamcommunity.com/profiles/76561190000000001')
    next(b for b in at.button if b.label == 'Load library').click().run()
    assert not at.exception and not at.error
    account = at.session_state[LIVE_KEY]
    assert account.dataset == '2026' and account.learned == 4
    tables = account.tables
    for table in ('recommendations', 'bundles'):
        assert not tables[table].empty
        assert not set(owned).intersection(tables[table].item_id)
    assert tables['games'].set_index('item_id').loc[tables['recommendations'].item_id, 'release_year'].gt(2016).any()
    for page in ['0_Featured', '3_Recommendations', '5_Bundles', '4_Model_comparison']:
        at.switch_page(f'pages/{page}.py').run()
        assert not at.error and not at.exception
        if page.startswith('4'):
            assert 'ALS + discovery' not in set(at.dataframe[0].value['Model'])
        else:
            assert any('2026 live' in h.proto.body for h in at.get('html'))
