"""Prepare an isolated 2026 snapshot. Run from the repo root with python -m extra_data.catalog_2026."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from cleaning.game_rules import DLC_SPEC, SOFTWARE_GENRES, name_role
from extra_data.als_2026 import load_libraries

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/steam_2026'
REVISION = '3466fde01ee75553ad9cfa3f67a84f3969ae7694'
CUTOFF = '2026-12-06'
SOURCE = DATA / f'fronkon-{REVISION[:7]}.csv'
REF = ROOT / 'cleaning/reference'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def parts(value):
    return [s.strip() for s in str(value).split(',') if s.strip()] if pd.notna(value) else []


def catalog(source):
    df = pd.read_csv(source, usecols=['AppID', 'Name', 'Genres', 'Tags', 'Categories', 'Price',
                                     'Initial price', 'Release date', 'Header image'], dtype={'AppID': str})
    df = df.rename(columns={'AppID': 'item_id', 'Name': 'name', 'Header image': 'header_image'})
    if df.item_id.duplicated().any() or not df.item_id.str.fullmatch('[0-9]+').all():
        raise ValueError('Expected unique numeric AppIDs')
    df['release'] = pd.to_datetime(df['Release date'], format='%b %d, %Y', errors='coerce')
    df['genres_clean'] = df.Genres.map(parts)
    df['tags'] = df.Tags.map(parts)
    overrides = pd.read_csv(REF / 'item_role_overrides.csv', dtype=str).set_index('app_id').role
    roles = df.item_id.map(overrides).fillna(df.name.fillna('').map(name_role)).fillna('game')
    usable = (roles.eq('game') & df.name.fillna('').str.strip().ne('') & df.release.le(CUTOFF)
              & df.genres_clean.map(lambda gs: bool(gs) and not set(gs).intersection(SOFTWARE_GENRES))
              & ~df.Categories.map(parts).map(lambda cats: DLC_SPEC in cats))
    df = df.loc[usable].copy()
    free = df.genres_clean.map(lambda gs: 'free to play' in {g.lower() for g in gs})
    price = df['Initial price'].where(df['Initial price'] > 0, df.Price)
    df['list_price'] = price.where((price > 0) | (free & price.eq(0)))
    twins = pd.read_csv(REF / 'same_game_app_ids.csv', dtype=str)
    groups = {}
    valid_ids = set(df.item_id)
    for _, group in twins.groupby('same_game'):
        ids = set(group.app_id)
        available = ids.intersection(valid_ids)
        if available:
            groups.update(dict.fromkeys(ids, min(available, key=int)))
    mapping = dict(zip(df.item_id, df.item_id))
    mapping.update(groups)
    lookup = pd.DataFrame(list(mapping.items()), columns=['item_id', 'game_group_id'])
    games = df[df.item_id.isin(set(mapping.values()))]
    return lookup, games[['item_id', 'name', 'genres_clean', 'tags', 'list_price', 'release', 'header_image']]


def prepare():
    inputs = [SOURCE, DATA / 'libraries.jsonl', REF / 'same_game_app_ids.csv', REF / 'item_role_overrides.csv']
    hashes = {p.name: digest(p) for p in inputs}
    lookup, games = catalog(SOURCE)
    owned, _ = load_libraries(DATA)
    raw = len(owned)
    owned['item_id'] = owned.item_id.map(lookup.set_index('item_id').game_group_id)
    owned = owned.dropna(subset=['item_id'])
    mapped = len(owned)
    owned['user_id'] = pd.factorize(owned.user_id, sort=True)[0].astype(str)
    owned = owned.groupby(['user_id', 'item_id'], as_index=False).playtime_min.sum()
    played = owned[owned.playtime_min > 0]
    if any(digest(p) != hashes[p.name] for p in inputs):
        raise RuntimeError('Inputs changed during preparation')
    run_id = '2026-' + hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:12]
    out = DATA / run_id
    out.mkdir(exist_ok=True)
    for name, frame in [('catalog', lookup), ('games', games), ('interactions', owned)]:
        frame.to_parquet(out / f'{name}.parquet', index=False)
    stats = dict(run_id=run_id, revision=REVISION, hashes=hashes, games=len(games), raw=raw, mapped=mapped,
                 played=len(played), active=played.user_id.nunique(), played_titles=played.item_id.nunique(),
                 recent_plays=int(played.item_id.isin(games[games.release.dt.year > 2016].item_id).sum()))
    (out / 'snapshot.json').write_text(json.dumps(stats, indent=2))
    print(stats)
    return out


if __name__ == '__main__':
    prepare()
