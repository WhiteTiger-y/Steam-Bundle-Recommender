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
        if page.startswith('5'):
            picker = next(widget for widget in at.selectbox if widget.label == 'Model')
            assert account.blend_weight == pytest.approx(4 / 24)
            assert picker.value == 'blend_2026'
            assert set(picker.options) == {'Popular', 'ALS + discovery', 'Blend'}
            assert [t.label for t in at.tabs] == ['Best Match (3)', 'Explore (3)', 'Budget (3)']
            for _, group in tables['bundles'].groupby('model'):
                assert group.item_id.is_unique and group.bundle_rank.nunique() == 9
                from app.live_bundles import price_tier
                assert group.groupby('bundle_rank').bundle_price.first().map(price_tier).tolist() == [
                    'Cheap', 'Medium', 'High'] * 3
            at.text_input[0].input('Battlefield')
            at.multiselect[0].select('FPS')
            at.multiselect[1].select('RPG')
            at.number_input[0].set_value(15.0)
            at.number_input[1].set_value(25.0)
            next(b for b in at.button if b.label == 'Apply preferences').click().run()
            assert not at.error and not at.exception
            updated = at.session_state[LIVE_KEY]
            assert 'blend_2026' in set(updated.tables['bundles'].model)
            assert updated.preferences.tags == ('FPS',)
            assert updated.preferences.interests == ('RPG',)
            assert updated.tables['bundles'].bundle_price.between(15, 25).all()
            assert updated.tables['bundles'].groupby('model').bundle_rank.nunique().eq(9).all()
            assert updated.learned == account.learned
            model = live_model.load(settings.ROOT / 'data/app_live_2026')
            cold = live.live_account(model, 'cold', [])
            assert cold.blend_weight == 0
            assert set(cold.tables['bundles'].model) == {'global_popularity'}
            blocked = updated.preferences.excluded(model.games)
            for name in ['bundles', 'recommendations']:
                assert not blocked.intersection(updated.tables[name].item_id)
                assert not updated.tables[name].empty
            at.number_input[0].set_value(30.0)
            next(b for b in at.button if b.label == 'Apply preferences').click().run()
            assert at.error and at.session_state[LIVE_KEY].preferences.minimum == 15
            at.number_input[0].set_value(0.0)
            at.number_input[1].set_value(0.0)
            next(b for b in at.button if b.label == 'Apply preferences').click().run()
            assert not at.exception and at.session_state[LIVE_KEY].tables['bundles'].empty
            next(b for b in at.button if b.label == 'Reset preferences').click().run()
            assert not at.exception and not at.error
            assert at.session_state[LIVE_KEY].preferences == account.preferences
            assert all(n.value is None for n in at.number_input)
            assert not at.multiselect[0].value and not at.multiselect[1].value
        if page.startswith('4'):
            assert 'ALS + discovery' not in set(at.dataframe[0].value['Model'])
        else:
            assert any('2026 live' in h.proto.body for h in at.get('html'))


def test_series_exclusion_matches_whole_words_and_trademarks():
    from app.live_bundles import Preferences
    games = pd.DataFrame(dict(item_id=list('abcd'), can_recommend=True, can_bundle=True,
                              name=['Battlefield™ 2042', 'Battlefield® 6', 'Battlefields', 'Another FPS']))
    assert Preferences('battlefield').excluded(games) == {'a', 'b'}
