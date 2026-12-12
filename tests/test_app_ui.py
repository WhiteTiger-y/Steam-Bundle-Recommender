"""The store look (app/ui.py), the Featured page's rows (app/featured.py), and the menu and Featured page in AppTest."""
import pandas as pd
import pytest

from app import contract, settings, ui
from app.bundles import PREFERRED_BUNDLE_MODEL, split_bundles, summarize
from app.data import PLAYER_KEY
from app.featured import SHELF_SIZE, catalog_shelf, gem_picks

HOME = str(settings.ROOT / 'app' / 'Home.py')
NASTY = '<script>alert("x")</script> & Co'


@pytest.fixture(scope='module')
def tables():
    return {name: contract.read_table(settings.MOCK_DATA_DIR, name) for name in contract.TABLES}


def test_images_need_a_steam_app_id():
    assert ui.image_url('620') == 'https://cdn.cloudflare.steamstatic.com/steam/apps/620/header.jpg'
    assert ui.image_url('620', images=False) is None
    assert ui.image_url('1);x:url(//evil') is None and ui.image_url('') is None


def test_a_tile_always_holds_the_name():
    game = ui.GameView('620', 'Portal 2')
    assert 'Portal 2' in ui.tile(game, images=True) and 'apps/620/' in ui.tile(game, images=True)
    assert 'Portal 2' in ui.tile(game, images=False) and 'sb-img' not in ui.tile(game, images=False)


def test_price_text():
    assert [ui.price_text(p) for p in [None, float('nan'), 0.0, 9.99, 1234.5]] == [
        'Price unknown', 'Price unknown', 'Free', '$9.99', '$1,234.50']


def test_data_is_escaped_everywhere(tables):
    game = ui.GameView('1', NASTY, genres=NASTY, price=5.0, why=NASTY, anchor=True, gem=True, rank=1)
    bundle = split_bundles(tables['bundles'][tables['bundles']['user_id'] == tables['bundles']['user_id'].iat[0]])[0]
    bundle = bundle.assign(bundle_reason=NASTY)
    summary = summarize(bundle, tables['games'])
    for text in [ui.game_rows([game], True), ui.shelf([game], True), ui.bundle_card(1, [game], summary, True),
                 ui.bundle_hero([game, game], summary, True), ui.intro(NASTY, NASTY), ui.findings([(NASTY,) * 3])]:
        assert '<script>' not in text and '&lt;script&gt;' in text


def test_catalog_shelf_takes_the_most_played_of_the_bands():
    games = pd.DataFrame({
        'item_id': ['1', '2', '3', '4'], 'name': ['A', 'B', 'C', 'D'], 'genres_clean': [['RPG'], [], [], []],
        'list_price': [1.0, 2.0, None, 4.0], 'can_price': [True, True, False, True],
        'can_recommend': [True, True, True, False], 'train_players': [5, 9, 7, 99],
        'popularity_band': ['popular', 'popular', 'mid', 'popular']})
    assert [g.name for g in catalog_shelf(games, ['popular'])] == ['B', 'A']
    lesser = catalog_shelf(games, ['mid', 'niche'])
    assert [g.name for g in lesser] == ['C'] and lesser[0].price is None
    assert len(catalog_shelf(games, ['popular'], size=1)) == 1


def test_gem_picks_skip_games_already_shown():
    recs = pd.DataFrame({'user_id': 'u', 'model': PREFERRED_BUNDLE_MODEL, 'rank': [3, 1, 2], 'item_id': ['3', '1', '2'],
                         'reason_type': ['hidden_gem', 'hidden_gem', 'similar_players']})
    assert gem_picks(recs, 'u')['item_id'].tolist() == ['1', '3']
    assert gem_picks(recs, 'u', skip=['1'])['item_id'].tolist() == ['3']
    assert gem_picks(recs, 'nobody').empty


def run_featured(player=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(HOME, default_timeout=30)
    if player is not None:
        at.session_state[PLAYER_KEY] = player
    return at.run()


def html(at):
    return ' '.join(h.proto.body for h in at.get('html'))


def test_featured_opens_with_a_bundle_and_switches_to_cold_start():
    at = run_featured()
    assert not at.exception
    assert at.title[0].value == 'Featured' and 'Top bundle for this player' in html(at)
    assert 'Mock data' in html(at) and 'warm' in html(at)
    next(b for b in at.button if b.label == 'New player').click().run()
    assert 'no games' in html(at) and 'No personalized bundle' in at.caption[0].value
    assert 'steamstatic' not in html(at)  # made-up IDs would show some other game's image


def test_featured_shows_the_first_bundle(tables):
    bundles = tables['bundles']
    user_id = bundles.loc[bundles['model'] == PREFERRED_BUNDLE_MODEL, 'user_id'].iat[0]
    at = run_featured(user_id)
    assert not at.exception
    assert 'Top bundle for this player' in html(at) and user_id in html(at)


def test_random_player_button(tables):
    at = run_featured()
    before = at.session_state[PLAYER_KEY]
    next(b for b in at.button if b.label == 'Random player').click().run()
    assert at.session_state[PLAYER_KEY] != before
    assert not at.exception
    assert at.session_state[PLAYER_KEY] in set(tables['player_profile']['user_id'])


@pytest.mark.parametrize('tier', contract.USER_TIERS)
def test_every_page_opens_for_every_tier(tables, tier):
    profile = tables['player_profile']
    at = run_featured(profile.loc[profile['user_tier'] == tier, 'user_id'].iat[0])
    for page in sorted((settings.ROOT / 'app' / 'pages').glob('*.py')):
        at.switch_page(f'pages/{page.name}').run()
        assert not at.exception, page.name


@pytest.mark.parametrize('low, high, widened', [(1.0, 1e6, False), (1.0, 1e6, True), (1e5, 1e6, True), (0.0, 1.0, True)])
def test_the_budget_line_has_no_emoji(tables, low, high, widened):
    bundle = split_bundles(tables['bundles'][tables['bundles']['user_id'] == tables['bundles']['user_id'].iat[0]])[0]
    summary = summarize(bundle.assign(budget_low=low, budget_high=high, budget_widened=widened), tables['games'])
    card = ui.bundle_card(1, [ui.GameView('1', 'A')], summary, True)
    assert not any(icon in card for icon in '✅⚠ℹ') and 'udget' in card
