import gzip
import importlib.util
import json
import urllib.parse
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fetch_steam', ROOT / 'steam_2026/fetch_steam_libraries.py')
fetch_steam = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_steam)

CONFIG = {'max_line_bytes': 1_000_000, 'max_ast_nodes': 100_000, 'max_nesting_depth': 50}
KEY = 'SECRETKEY123'


def write_raw(folder):
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        "{'user_id': 'alice', 'steam_id': '76561197970982479', 'items_count': 0, 'items': []}",
        "{'user_id': 'bob', 'steam_id': '76561197970982480', 'items_count': 0, 'items': []}",
        "{'user_id': 'carol', 'steam_id': '76561197970982481', 'items_count': 0, 'items': []}",
        "{'user_id': 'dup', 'steam_id': '76561197970982479', 'items_count': 0, 'items': []}",
        "{'user_id': 'bad', 'steam_id': '123', 'items_count': 0, 'items': []}",
    ]
    with gzip.open(folder / 'australian_users_items.json.gz', 'wt', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


class FakeSteam:
    """Answers like GetOwnedGames: alice public, bob private, carol rate-limited once then public."""

    def __init__(self):
        self.calls, self.carol_429 = [], 1

    def __call__(self, url, timeout=30):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert query['key'] == [KEY]
        steam_id = query['steamid'][0]
        self.calls.append(steam_id)
        if steam_id.endswith('479'):
            return 200, json.dumps({'response': {'game_count': 2, 'games': [
                {'appid': 10, 'name': 'Counter-Strike', 'playtime_forever': 120},
                {'appid': 620, 'name': 'Portal 2', 'playtime_forever': 0, 'playtime_2weeks': 0}]}}).encode()
        if steam_id.endswith('480'):
            return 200, b'{"response": {}}'
        if self.carol_429:
            self.carol_429 -= 1
            return 429, b''
        return 200, json.dumps({'response': {'game_count': 0}}).encode()


def test_fetch_resume_and_build(tmp_path):
    raw, out = tmp_path / 'raw2016', tmp_path / 'steam_2026'
    write_raw(raw)
    steam, sleeps, logs = FakeSteam(), [], []
    counts = fetch_steam.fetch(out, raw, CONFIG, KEY, opener=steam, sleep=sleeps.append, log=logs.append)
    assert counts == {'ok': 2, 'private': 1, 'error': 0}
    assert steam.calls.count('76561197970982479') == 1        # duplicate Steam ID fetched once
    assert 30 in sleeps                                        # backed off after the 429
    again = fetch_steam.fetch(out, raw, CONFIG, KEY, opener=steam, sleep=sleeps.append, log=logs.append)
    assert again == {'ok': 0, 'private': 0, 'error': 0}         # resumed: nothing left to fetch
    assert fetch_steam.status(out, log=logs.append) == {'ok': 2, 'private': 1}
    fetch_steam.build(out, log=logs.append)
    with gzip.open(out / 'raw/australian_users_items.json.gz', 'rt', encoding='utf-8') as handle:
        rows = {r['user_id']: r for r in map(json.loads, handle)}
    assert set(rows) == {'alice', 'carol'}                      # private profile left out
    assert rows['alice']['items'][1] == {'item_id': '620', 'item_name': 'Portal 2',
                                         'playtime_forever': 0, 'playtime_2weeks': 0}
    assert rows['carol']['items_count'] == 0
    written = ''.join(p.read_text(errors='ignore') for p in out.rglob('*') if p.is_file() and p.suffix != '.gz')
    assert KEY not in written and KEY not in ''.join(logs)      # the key never reaches disk or logs


def test_rejected_key_stops_the_run(tmp_path):
    raw, out = tmp_path / 'raw2016', tmp_path / 'steam_2026'
    write_raw(raw)
    logs = []
    counts = fetch_steam.fetch(out, raw, CONFIG, KEY, opener=lambda url, timeout=30: (403, b''),
                               sleep=lambda s: None, log=logs.append)
    assert counts == {'ok': 0, 'private': 0, 'error': 0}
    assert any('refused the key' in line for line in logs)


def test_max_calls_and_rate_gap(tmp_path):
    raw, out = tmp_path / 'raw2016', tmp_path / 'steam_2026'
    write_raw(raw)
    sleeps, clock = [], iter(range(0, 100))
    counts = fetch_steam.fetch(out, raw, CONFIG, KEY, per_second=0.5, max_calls=2, opener=FakeSteam(),
                               sleep=sleeps.append, clock=lambda: next(clock) * 0.0, log=lambda m: None)
    assert sum(counts.values()) == 2
    assert pytest.approx(2.0) in sleeps                         # 0.5 calls/s = 2 s between calls


def test_shards_split_players_and_merge_combines_them(tmp_path):
    raw = tmp_path / 'raw2016'
    write_raw(raw)
    outs = [tmp_path / f'person{i}' for i in (1, 2, 3)]
    fetched = []
    for i, out in enumerate(outs, start=1):
        steam = FakeSteam()
        steam.carol_429 = 0
        fetch_steam.fetch(out, raw, CONFIG, KEY, opener=steam, sleep=lambda s: None, log=lambda m: None,
                          shard=(i, 3))
        fetched.append(set(steam.calls))
    assert set().union(*fetched) == {'76561197970982479', '76561197970982480', '76561197970982481'}
    assert sum(len(f) for f in fetched) == 3                          # nobody fetched twice
    total = fetch_steam.merge(outs[0], [outs[1] / 'libraries.jsonl', outs[2] / 'libraries.jsonl'], log=lambda m: None)
    assert total == 3
    assert fetch_steam.merge(outs[0], [outs[1] / 'libraries.jsonl'], log=lambda m: None) == 3   # merging twice is safe
    with pytest.raises(Exception):
        fetch_steam.parse_shard('4/3')


def test_progress_bar_draws_one_line(tmp_path):
    import io
    raw, out = tmp_path / 'raw2016', tmp_path / 'steam_2026'
    write_raw(raw)
    stream = io.StringIO()
    bar = fetch_steam.ProgressBar(3, stream=stream, width=10)
    bar.update(1, {'ok': 1, 'private': 0, 'error': 0})
    bar.update(3, {'ok': 2, 'private': 1, 'error': 0})
    bar.close()
    text = stream.getvalue()
    assert text.count('\r') == 2 and text.endswith('\n')
    assert '[##########] 3/3' in text and 'private 1' in text
    steam = FakeSteam()
    steam.carol_429 = 0
    counts = fetch_steam.fetch(out, raw, CONFIG, KEY, opener=steam, sleep=lambda s: None, log=lambda m: None, bar=True)
    assert sum(counts.values()) == 3
