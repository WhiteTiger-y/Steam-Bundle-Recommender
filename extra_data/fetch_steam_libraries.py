"""Fetch today's Steam libraries for the players in the 2016 dataset (a second, separate data set).

The 2016 file `australian_users_items.json(.gz)` lists each player's `steam_id`.
This script asks the official Steam Web API (IPlayerService/GetOwnedGames) for the
same players' libraries now, one call per player, and writes a file in the same
format as the 2016 one. The 2016 snapshot stays the project's main data set; the
2026 set sits beside it in `data/steam_2026/` and is never mixed in.

Usage (from the repository root, with your own key in an environment variable):

    # PowerShell:  $env:STEAM_API_KEY = "<your key>"
    python extra_data/fetch_steam_libraries.py fetch      # resumable; stops below the daily limit
    python extra_data/fetch_steam_libraries.py status     # progress so far
    python extra_data/fetch_steam_libraries.py build      # write raw/australian_users_items.json.gz

Rules it follows:
- One call per second by default and at most `--max-calls` per run (default 95,000),
  under the Steam Web API's 100,000 calls a day. Run `fetch` again the next day to continue.
- Private or friends-only profiles return nothing; they are recorded as `private`, not retried.
- HTTP 429 (too many requests): waits with growing pauses, then stops the run.
- HTTP 401/403: stops at once (missing or rejected key).
- The key is read from STEAM_API_KEY only, never written to disk and never printed.
"""
import argparse
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cleaning.common import load_config, parse_record, source_path  # noqa: E402

API_URL = 'https://api.steampowered.com/IPlayerService/GetOwnedGames/v1/'
USERS_FILE = 'australian_users_items.json'


class StopRun(Exception):
    """The run must stop (bad key, too many requests); progress so far is kept."""


def players_2016(raw_dir, config):
    """(user_id, steam_id) for every 2016 player with a valid 17-digit Steam ID, deduplicated."""
    path = source_path(raw_dir, USERS_FILE)
    opener = gzip.open if path.suffix == '.gz' else open
    seen, players = set(), []
    with opener(path, 'rb') as stream:
        for line in stream:
            if not line.strip() or len(line) > config['max_line_bytes']:
                continue
            try:
                record = parse_record(line.decode('utf-8', 'replace'), config)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                continue
            steam_id = str(record.get('steam_id') or '').strip()
            if len(steam_id) == 17 and steam_id.isdigit() and steam_id not in seen:
                seen.add(steam_id)
                players.append((str(record.get('user_id')), steam_id))
    return players


def done_steam_ids(progress_path):
    if not progress_path.exists():
        return set()
    done = set()
    with progress_path.open(encoding='utf-8') as handle:
        for line in handle:
            try:
                done.add(json.loads(line)['steam_id'])
            except (ValueError, KeyError):
                continue
    return done


def default_opener(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, response.read()


def fetch_one(steam_id, key, opener=default_opener, sleep=time.sleep, max_retries=4):
    """('ok', games) or ('private', []) for one player. Raises StopRun on 401/403 or lasting 429."""
    query = urllib.parse.urlencode({'key': key, 'steamid': steam_id, 'include_appinfo': 1,
                                    'include_played_free_games': 1, 'format': 'json'})
    url = f'{API_URL}?{query}'
    pause = 30
    for attempt in range(max_retries + 1):
        try:
            status, body = opener(url)
        except urllib.error.HTTPError as error:
            status, body = error.code, b''
        except (urllib.error.URLError, TimeoutError, OSError):
            status, body = None, b''
        if status == 200:
            response = json.loads(body or b'{}').get('response', {})
            if 'game_count' not in response:
                return 'private', []
            games = [{'item_id': str(g['appid']), 'item_name': g.get('name', ''),
                      'playtime_forever': int(g.get('playtime_forever', 0)),
                      'playtime_2weeks': int(g.get('playtime_2weeks', 0))}
                     for g in response.get('games', [])]
            return 'ok', games
        if status in (401, 403):
            raise StopRun(f'Steam refused the key (HTTP {status}). Check STEAM_API_KEY.')
        if attempt == max_retries:
            if status == 429:
                raise StopRun('Steam keeps answering 429 (too many requests). Try again later.')
            return 'error', []
        sleep(pause if status == 429 else 5)
        pause = min(pause * 2, 600)
    return 'error', []


def fetch(out_dir, raw_dir, config, key, per_second=1.0, max_calls=95_000, limit=None,
          opener=default_opener, sleep=time.sleep, clock=time.monotonic, log=print):
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = out_dir / 'libraries.jsonl'
    players = players_2016(raw_dir, config)
    done = done_steam_ids(progress)
    todo = [p for p in players if p[1] not in done]
    if limit is not None:
        todo = todo[:limit]
    log(f'2016 players with a Steam ID: {len(players):,} | already fetched: {len(done):,} | this run: '
        f'{min(len(todo), max_calls):,}')
    gap = 1.0 / per_second
    calls, counts, last = 0, {'ok': 0, 'private': 0, 'error': 0}, None
    with progress.open('a', encoding='utf-8') as handle:
        for user_id, steam_id in todo:
            if calls >= max_calls:
                log(f'Reached {max_calls:,} calls for this run; run fetch again tomorrow to continue.')
                break
            if last is not None:
                wait = gap - (clock() - last)
                if wait > 0:
                    sleep(wait)
            last = clock()
            try:
                status, games = fetch_one(steam_id, key, opener, sleep)
            except StopRun as stop:
                log(str(stop))
                break
            calls += 1
            counts[status] += 1
            handle.write(json.dumps({'steam_id': steam_id, 'user_id': user_id, 'status': status,
                                     'fetched_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                                     'game_count': len(games), 'games': games}) + '\n')
            handle.flush()
            if calls % 1000 == 0:
                log(f'{calls:,} calls | ok {counts["ok"]:,} | private {counts["private"]:,} | error {counts["error"]:,}')
    log(f'Run finished: {calls:,} calls | ok {counts["ok"]:,} | private {counts["private"]:,} | '
        f'error {counts["error"]:,}')
    return counts


def latest_records(progress_path):
    """Newest record per Steam ID (a later run can retry an earlier error)."""
    latest = {}
    with progress_path.open(encoding='utf-8') as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            latest[record['steam_id']] = record
    return latest


def status(out_dir, log=print):
    progress = out_dir / 'libraries.jsonl'
    if not progress.exists():
        log('Nothing fetched yet.')
        return {}
    counts = {}
    for record in latest_records(progress).values():
        counts[record['status']] = counts.get(record['status'], 0) + 1
    log(json.dumps(counts, indent=2))
    return counts


def build(out_dir, log=print):
    """Write raw/australian_users_items.json.gz in the 2016 format from the public libraries."""
    records = [r for r in latest_records(out_dir / 'libraries.jsonl').values() if r['status'] == 'ok']
    raw = out_dir / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw / f'{USERS_FILE}.gz', 'wt', encoding='utf-8') as handle:
        for r in records:
            handle.write(json.dumps({'user_id': r['user_id'], 'steam_id': r['steam_id'],
                                     'items_count': len(r['games']), 'items': r['games']}) + '\n')
    summary = {'players_written': len(records), 'built_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
               'source': 'Steam Web API IPlayerService/GetOwnedGames, public profiles only'}
    (out_dir / 'build_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    log(f'Wrote {len(records):,} players to {raw / (USERS_FILE + ".gz")}')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('command', choices=['fetch', 'status', 'build'])
    parser.add_argument('--out', default='data/steam_2026', help='output folder (default data/steam_2026)')
    parser.add_argument('--per-second', type=float, default=1.0, help='calls per second (default 1)')
    parser.add_argument('--max-calls', type=int, default=95_000, help='calls per run (default 95,000)')
    parser.add_argument('--limit', type=int, default=None, help='only the next N players (for a trial run)')
    args = parser.parse_args(argv)
    out_dir = (ROOT / args.out).resolve()
    if args.command == 'status':
        status(out_dir)
    elif args.command == 'build':
        build(out_dir)
    else:
        key = os.environ.get('STEAM_API_KEY', '').strip()
        if not key:
            sys.exit('Set STEAM_API_KEY first (PowerShell: $env:STEAM_API_KEY = "<your key>").')
        config = load_config(ROOT)
        fetch(out_dir, config['raw_dir'], config, key, args.per_second, args.max_calls, args.limit)


if __name__ == '__main__':
    main()
