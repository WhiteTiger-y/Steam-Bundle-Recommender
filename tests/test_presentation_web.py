import json
import re
import threading
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from conftest import ROOT, load_notebook_module

WEB = 'docs/presentation/web'
serve = load_notebook_module(f'{WEB}/serve.py', 'web_serve')   # also puts its folder on the path
import play as web_play  # noqa: E402

STEAM_ID = '7656119' + '0' * 9 + '1'   # made up


@pytest.fixture(scope='module')
def show():
    text = (ROOT / WEB / 'data.js').read_text(encoding='utf-8')
    return json.loads(text.removeprefix('window.SHOW = ').rstrip().removesuffix(';'))


@pytest.fixture
def site():
    servers = []

    def start(**kwargs):
        server = ThreadingHTTPServer(('127.0.0.1', 0), partial(serve.Handler, **kwargs))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f'http://127.0.0.1:{server.server_port}'
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def post(url, body, kind='application/json'):
    request = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': kind})
    try:
        with urllib.request.urlopen(request) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        text = error.read().decode()
        return error.code, json.loads(text) if text.startswith('{') else text


def test_sprite_has_one_step_per_number_and_keeps_the_sign():
    digits = web_play.sprite(np.r_[np.zeros(62), 1.0, -1.0])
    assert len(digits) == 64 and digits[0] == '4' and digits[62:] == '80'
    assert web_play.sprite(np.zeros(64)) == '4' * 64


def test_data_holds_no_player_and_agrees_with_the_numbers_page(show):
    text = json.dumps(show)
    assert not re.search(r'7656119\d{10}', text) and 'user_id' not in text
    numbers = (ROOT / 'docs/presentation/track_b_numbers.md').read_text(encoding='utf-8')
    for score in show['test']['scores']:
        assert f"| {100 * score['hit']:.1f}% | {100 * score['low']:.1f}% to {100 * score['high']:.1f}% |" in numbers
    assert f"{show['catalog']['blend']:,}" in numbers and f"${show['example']['price']:.2f}" == '$48.70'


def test_words_on_the_page_match_the_data(show):
    page = ''.join((ROOT / WEB / f).read_text(encoding='utf-8') for f in ['index.html', 'show.js'])
    hits = {s['model']: s['hit'] for s in show['test']['scores']}
    assert f"finds it for {100 * hits['ALS']:.0f} players" in page and f"find it for {100 * hits['Popular in your genre']:.0f} players" in page
    assert round(hits['ALS'] / hits['Popular'], 2) == 1.40 and '40% more than popularity' in page
    catalog = show['catalog']
    assert round(catalog['blend'] / catalog['popular']) == 14 and round(catalog['als'] / catalog['popular']) == 9
    assert f"{catalog['games']:,}" in page and f"{show['season']['recent_games']:,}" in page
    assert [s[0] for s in show['stops']][:3] == ['Load', 'Clean games', 'Clean players'] and len(show['stops']) == 11


def test_lookup_returns_the_bundles_without_the_account(site, monkeypatch, capfd):
    from app import live
    monkeypatch.setattr(live, 'fetch_library', lambda account, key: (STEAM_ID, [{'item_id': '620'}]))
    monkeypatch.setattr(web_play, 'play', lambda model, user_id, games: {'owned': len(games), 'user_is_hashed': STEAM_ID not in user_id})
    status, body = post(site(model=object()) + '/api/play', {'account': STEAM_ID})
    assert status == 200 and body == {'owned': 1, 'user_is_hashed': True}
    assert STEAM_ID not in ''.join(capfd.readouterr())


def test_lookup_problems_are_readable_and_never_show_the_account(site, monkeypatch, capfd):
    from app import live
    url = site(model=object()) + '/api/play'

    def private(account, key):
        raise live.LiveError(live.PRIVATE)

    def broken(account, key):
        raise RuntimeError(f'secret {account}')
    monkeypatch.setattr(live, 'fetch_library', private)
    assert post(url, {'account': STEAM_ID}) == (422, {'error': live.PRIVATE})
    monkeypatch.setattr(live, 'fetch_library', broken)
    status, body = post(url, {'account': STEAM_ID})
    assert status == 500 and STEAM_ID not in body['error'] and STEAM_ID not in ''.join(capfd.readouterr())


def test_without_a_key_the_page_still_opens(site):
    url = site(problem='STEAM_API_KEY is not set')
    with urllib.request.urlopen(url) as reply:
        assert b'Wanna try?' in reply.read()
    assert post(url + '/api/play', {'account': 'x'}) == (503, {'error': 'STEAM_API_KEY is not set'})


@pytest.mark.parametrize('path', ['/serve.py', '/README.md', '/../../../config/local.json', '/fonts/'])
def test_only_page_files_are_served(site, path):
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(site(problem='x') + path)
    assert error.value.code == 404


def test_other_sites_cannot_post_a_form(site):
    assert post(site(model=object()) + '/api/play', {'account': 'x'}, 'text/plain')[0] == 404


def test_the_key_prompt_rejects_mistakes_and_never_prints_the_key(monkeypatch, capsys):
    monkeypatch.setenv('STEAM_API_KEY', '')
    answers = iter(['not a key', ' "' + 'ab' * 16 + '" '])
    serve.ask_for_key(lambda prompt: next(answers))
    assert serve.steam_api_key() == 'ab' * 16 and 'ab' * 16 not in capsys.readouterr().out
    monkeypatch.setenv('STEAM_API_KEY', '')
    serve.ask_for_key(lambda prompt: '')
    assert not serve.steam_api_key()


def test_the_full_app_gets_the_newest_folders_unless_the_terminal_says_otherwise(tmp_path):
    for name in ['app_export', 'app_live_2026']:
        (tmp_path / 'data' / name).mkdir(parents=True)
    env = serve.app_environment({'STEAM_APP_DATA_DIR': ' '}, tmp_path)
    assert env['STEAM_APP_DATA_DIR'].endswith('app_export') and env['STEAM_APP_LIVE_DIR'].endswith('app_live_2026')
    (tmp_path / 'data/app_export_insights').mkdir()
    assert serve.app_environment({}, tmp_path)['STEAM_APP_DATA_DIR'].endswith('app_export_insights')
    assert serve.app_environment({'STEAM_APP_DATA_DIR': 'mine'}, tmp_path)['STEAM_APP_DATA_DIR'] == 'mine'


def test_a_second_copy_says_it_is_already_running(site, monkeypatch):
    port = site(problem='x').rsplit(':', 1)[1]
    monkeypatch.setattr('sys.argv', ['serve.py', '--port', port, '--no-browser', '--no-app'])
    with pytest.raises(SystemExit, match='Already running'):
        serve.main()
