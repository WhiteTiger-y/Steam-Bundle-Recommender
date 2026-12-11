"""Write deterministic mock Parquet files for every contract table.

The app runs on these until it is pointed at an export of a real run
(``app/export.py``). Players, games and numbers are made up; the same seed always gives the same files, and
every file passes ``app/contract.py``, cross-table checks included.

    python app/make_mock_data.py                 # writes app/mock_data/
    python app/make_mock_data.py --out some/dir --seed 7
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from app.contract import (ALL_PLAYERS, SPLITS, TABLES, ContractError, anonymize_user_id,  # noqa: E402
                          arrow_schema, eval_group_labels, popularity_bands, table_path, validate_folder)
from app.export import reason_texts  # noqa: E402  (the export's sentences, so mock text reads like real text)
from app.settings import DEFAULT_USER_ID_SALT, MOCK_DATA_DIR  # noqa: E402

SEED = 42
N_PLAYERS = 200
N_GAMES = 300
K = 20
# The five models Track B chose (models/chosen_models.json), with its labels; the blend is the default.
POP, GENRE, ALS, ALS_GEM, BLEND = MODELS = (
    'global_popularity', 'genre_popularity', 'als_preference_weight_r64_a20', 'als_preference_weight_r64_a20_gem4',
    'blend_als_pop_K10')
LABELS = {POP: 'Popular', GENRE: 'Popular in your genre', ALS: 'ALS', ALS_GEM: 'ALS + gem boost',
          BLEND: 'Blend (final)'}
DEFAULT_MODEL = BLEND
BUNDLE_MODEL = ALS_GEM  # Track A builds bundles from <run>/models/als_gem/bundle_candidates
GEM_BONUS = 0.15   # mock gem boost: added to the score of games outside the popular band
BLEND_K = 10       # mock blend: the ALS part weighs n / (n + BLEND_K) for n liked games
BUDGETS = ((0.0, 20.0), (20.0, 40.0), (40.0, 80.0))
METRIC_KS = (10, 20, 50)
RUN_ID = 'mock-run'
EXPORTED_AT = '2026-12-04T00:00:00Z'  # fixed, so the files are reproducible

# Mirrors of config/local.example.json defaults
TIER_EDGES = (5, 20)
EVAL_EDGES = (10, 20)
MIN_SPLIT_PLAYED = 5
GENRE_SHRINKAGE = 10.0
GENRE_CLIP = (-1.0, 1.5)
NON_TASTE = {'Early Access', 'Free to Play', 'Massively Multiplayer'}
BAND_EDGES = (5, 25)  # popularity_band_edges: the pipeline uses [100, 1000] over ~70K players; scaled to 200
EVAL_GROUPS = eval_group_labels(MIN_SPLIT_PLAYED, *EVAL_EDGES)

GENRES = ['Action', 'Adventure', 'Casual', 'Indie', 'RPG', 'Racing', 'Simulation', 'Sports', 'Strategy']
GENRE_WEIGHTS = [0.22, 0.14, 0.10, 0.22, 0.10, 0.04, 0.08, 0.04, 0.06]
EXTRA_TAGS = ['Singleplayer', 'Multiplayer', 'Co-op', 'Open World', 'Story Rich', 'Pixel Graphics', 'Atmospheric',
              'Difficult', 'Puzzle', 'Sci-fi', 'Fantasy', 'Horror', 'Survival', 'Great Soundtrack']
ADJECTIVES = ['Crimson', 'Silent', 'Hollow', 'Iron', 'Neon', 'Lost', 'Burning', 'Frozen', 'Hidden', 'Wild',
              'Broken', 'Golden', 'Shadow', 'Electric', 'Quiet', 'Endless', 'Paper', 'Clockwork']
NOUNS = ['Harbor', 'Frontier', 'Garden', 'Circuit', 'Kingdom', 'Signal', 'Orchard', 'Station', 'Labyrinth',
         'Voyage', 'Archive', 'Summit', 'Colony', 'Engine', 'Tide', 'Lantern']
PRICES = [0.99, 2.99, 4.99, 9.99, 14.99, 19.99, 29.99, 39.99, 59.99]
PRICE_WEIGHTS = [0.06, 0.12, 0.16, 0.22, 0.16, 0.12, 0.08, 0.05, 0.03]
LABEL_WEIGHT = {'like': 1.0, 'inferred_like': 0.55, 'unknown': 0.15, 'not_like': 0.0}


def make_games(rng):
    names = [f'{a} {n}' for a, n in itertools.product(ADJECTIVES, NOUNS)]
    rng.shuffle(names)
    names = [names[i % len(names)] + (' II' if i >= len(names) else '') for i in range(N_GAMES)]
    rows = []
    for i in range(N_GAMES):
        has_metadata = rng.random() > 0.05
        genres = sorted(rng.choice(GENRES, size=rng.integers(1, 4), replace=False, p=GENRE_WEIGHTS).tolist())
        free = has_metadata and rng.random() < 0.10
        if not has_metadata:
            genres, tags, is_free, price = [], [], None, None
        else:
            tags = genres + sorted(rng.choice(EXTRA_TAGS, size=rng.integers(2, 6), replace=False).tolist())
            is_free = bool(free)
            price = 0.0 if free else (None if rng.random() < 0.03 else float(rng.choice(PRICES, p=PRICE_WEIGHTS)))
            if free:
                genres = genres + ['Free to Play']
        rows.append({'item_id': str(900000 + 10 * i), 'name': names[i], 'genres_clean': genres, 'tags': tags,
                     'list_price': price, 'can_price': price is not None, 'is_free': is_free,
                     'can_recommend': bool(rng.random() > 0.08)})
    games = pd.DataFrame(rows)
    popularity = rng.pareto(1.1, N_GAMES) + 0.05
    return games, popularity / popularity.sum()


def make_library(rng, games, popularity):
    raw_names = [f'mock_player_{i:04d}' for i in range(N_PLAYERS)]
    user_ids = [anonymize_user_id(name, salt=DEFAULT_USER_ID_SALT) for name in raw_names]
    rows = []
    for user_id in user_ids:
        if rng.random() < 0.15:
            continue  # empty library
        size = int(np.clip(rng.lognormal(2.8, 1.0), 1, 150))
        owned = rng.choice(len(games), size=size, replace=False, p=popularity)
        never_plays = rng.random() < 0.05
        for index in owned:
            draw = rng.random()
            if draw < 0.02:
                minutes = None
            elif never_plays or draw < 0.38:
                minutes = 0
            else:
                minutes = int(rng.lognormal(6.0, 1.5)) + 1
            status = 'unknown' if minutes is None else ('unplayed' if minutes == 0 else 'played')
            label = (str(rng.choice(['like', 'inferred_like', 'unknown', 'not_like'], p=[0.15, 0.30, 0.52, 0.03]))
                     if status == 'played' else 'unknown')
            rows.append({'user_id': user_id, 'item_id': games['item_id'].iat[index], 'play_status': status,
                         'playtime_min': minutes, 'preference_label': label})
    library = pd.DataFrame(rows).sort_values(['user_id', 'item_id'], ignore_index=True)
    library['playtime_min'] = library['playtime_min'].astype('Int64')
    # The two hidden games (validation, test) of each evaluated player have no training label.
    played = library[library['play_status'] == 'played']
    evaluated = played.groupby('user_id')['item_id'].transform('size') >= MIN_SPLIT_PLAYED
    hidden = played[evaluated].groupby('user_id').sample(n=2, random_state=rng.integers(2**31)).index
    library['preference_label'] = library['preference_label'].astype(object)
    library.loc[hidden, 'preference_label'] = None
    return user_ids, library


def make_profile(user_ids, library):
    counts = (library.assign(played=library['play_status'] == 'played',
                             unplayed=library['play_status'] == 'unplayed')
              .groupby('user_id').agg(library_owned_games=('item_id', 'size'),
                                      library_played_games=('played', 'sum'),
                                      library_unplayed_games=('unplayed', 'sum')))
    profile = (pd.DataFrame({'user_id': user_ids}).join(counts, on='user_id')
               .fillna(0).astype({c: 'int64' for c in counts.columns}))
    owned, played = profile['library_owned_games'], profile['library_played_games']
    profile['user_tier'] = np.select(
        [owned == 0, played == 0, played < TIER_EDGES[0], played < TIER_EDGES[1]],
        ['no_games', 'unplayed_library', 'cold', 'medium'], 'warm')
    profile['backlog_share'] =profile['library_unplayed_games'] / owned.where(owned > 0)
    train_played = played - 2
    profile['eval_group'] = np.select(
        [played < MIN_SPLIT_PLAYED, train_played < EVAL_EDGES[0], train_played < EVAL_EDGES[1]],
        [None, EVAL_GROUPS[0], EVAL_GROUPS[1]], EVAL_GROUPS[2])
    return profile[TABLES['player_profile'].column_names]


def make_genres(library, games):
    """A small pandas copy of cleaning/03 user_genre_scores on the training-visible played games."""
    genres_of = games.set_index('item_id')['genres_clean']
    train = library[(library['play_status'] == 'played') & library['preference_label'].notna()].copy()
    train['genres'] = train['item_id'].map(lambda i: [g for g in genres_of[i] if g not in NON_TASTE])
    train = train[train['genres'].map(len) > 0]
    train['unit'] = 1.0 / train['genres'].map(len)
    train['like'] = train['unit'] * train['preference_label'].map(LABEL_WEIGHT)
    per = (train.explode('genres').rename(columns={'genres': 'genre'})
           .groupby(['user_id', 'genre']).agg(played_games=('item_id', 'size'), exposure_weight=('unit', 'sum'),
                                              like_weight=('like', 'sum')).reset_index())
    population = per.groupby('genre').agg(e=('exposure_weight', 'sum'), lw=('like_weight', 'sum'))
    population['share'] = population['e'] / population['e'].sum()
    population['rate'] = population['lw'] / population['e']
    users = per.groupby('user_id')['exposure_weight'].sum().rename('user_exposure')
    grid = pd.MultiIndex.from_product([users.index, population.index], names=['user_id', 'genre'])
    scores = (per.set_index(['user_id', 'genre']).reindex(grid).fillna(0).reset_index()
              .join(users, on='user_id').join(population[['share', 'rate']], on='genre'))
    k, (low, high) = GENRE_SHRINKAGE, GENRE_CLIP
    share = (scores['exposure_weight'] + k * scores['share']) / (scores['user_exposure'] + k)
    rate = (scores['like_weight'] + k * scores['rate']) / (scores['exposure_weight'] + k)
    scores['exposure_score'] = np.log(share / scores['share']).clip(low, high)
    scores['satisfaction_score'] = np.log(rate / scores['rate']).clip(low, high).where(scores['rate'] > 0)
    scores['played_games'] = scores['played_games'].astype('int64')
    return scores[TABLES['player_genres'].column_names]


def make_recommendations(rng, profile, library, games, genres):
    """Lists for the five models, shaped like Track B's (models/05_recommendations).

    Popularity and genre popularity cover every player. The two ALS models only
    cover players with a liked game (as the real ones), so the app's fallback to
    the default model shows up in the mock data too. The blend mixes ALS + gem
    with popularity, and is pure popularity without a liked game.
    """
    owned = library.groupby('user_id')['item_id'].agg(set)
    liked = (library[library['preference_label'].isin(['like', 'inferred_like'])]
             .groupby('user_id')['item_id'].agg(list))
    candidates = games[games['can_recommend']]
    by_pop = candidates.sort_values(['train_players', 'item_id'], ascending=[False, True])
    genres_of = games.set_index('item_id')['genres_clean']
    exposure = genres.pivot(index='user_id', columns='genre', values='exposure_score')
    main_genre = genres.sort_values(['played_games', 'genre'], ascending=[False, True]).groupby('user_id')['genre'].first()
    max_players = max(int(games['train_players'].max()), 1)

    def because(item, likes):
        """The liked game sharing the most genres with `item` (the mock's stand-in for ALS similarity)."""
        mine = set(genres_of[item])
        return max(likes, key=lambda g: (len(mine & set(genres_of[g])), g))

    rows = []
    for user_id in profile['user_id']:
        pool = by_pop[~by_pop['item_id'].isin(owned.get(user_id, set()))]
        lists = {POP: [(r.item_id, None, 'popular', None) for r in pool.head(K).itertuples()]}
        if user_id in main_genre.index:
            genre = main_genre[user_id]
            match = pool['genres_clean'].map(lambda g: genre in g)
            ordered = pd.concat([pool[match], pool[~match]]).head(K)
            lists[GENRE] = [(r.item_id, None, 'genre_match' if genre in r.genres_clean else 'popular', None)
                            for r in ordered.itertuples()]
        else:
            lists[GENRE] = lists[POP]
        likes = liked.get(user_id, [])
        if not likes:
            lists[BLEND] = lists[POP]
        else:
            taste = exposure.loc[user_id] if user_id in exposure.index else None
            frame = pool[['item_id', 'genres_clean', 'train_players', 'popularity_band']].copy()
            frame['affinity'] = [
                float(np.mean([taste[g] for g in gs if g in taste.index])) if taste is not None
                and any(g in taste.index for g in gs) else 0.0 for gs in frame['genres_clean']]
            frame['score'] = (0.5 * frame['affinity'] + 0.3 * frame['train_players'] / max_players
                              + 0.2 * rng.random(len(frame))).round(4)
            frame['gem_score'] = (frame['score'] + GEM_BONUS * (frame['popularity_band'] != 'popular')).round(4)
            frame['reason'] = np.where(frame['popularity_band'] != 'popular', 'hidden_gem', 'similar_players')
            for model, column in [(ALS, 'score'), (ALS_GEM, 'gem_score')]:
                top = frame.sort_values([column, 'item_id'], ascending=[False, True]).head(K)
                lists[model] = [(r.item_id, getattr(r, column), r.reason, because(r.item_id, likes))
                                for r in top.itertuples()]
            weight = len(likes) / (len(likes) + BLEND_K)
            gem_rank = frame['gem_score'].rank(ascending=False, method='first')
            frame['als_part'] = weight / gem_rank
            frame['pop_part'] = (1 - weight) / np.arange(1, len(frame) + 1)   # pool is in popularity order
            frame['blend'] = (frame['als_part'] + frame['pop_part']).round(6)
            top = frame.sort_values(['blend', 'item_id'], ascending=[False, True]).head(K)
            lists[BLEND] = [(r.item_id, r.blend, r.reason, because(r.item_id, likes)) if r.als_part >= r.pop_part
                            else (r.item_id, r.blend, 'popular', None) for r in top.itertuples()]
        for model in MODELS:
            for rank, (item, score, kind, pointer) in enumerate(lists.get(model, []), start=1):
                rows.append({'user_id': user_id, 'model': model, 'rank': rank, 'item_id': item, 'score': score,
                             'reason_type': kind, 'because_item_id': pointer})
    recs = pd.DataFrame(rows)
    recs['score'] = recs['score'].astype('float64')
    recs['reason_text'] = reason_texts(recs, games.set_index('item_id')['name'].dropna(), main_genre)
    return recs[TABLES['recommendations'].column_names]


def make_models():
    return pd.DataFrame({'model': list(MODELS), 'label': [LABELS[m] for m in MODELS],
                         'is_default': [m == DEFAULT_MODEL for m in MODELS],
                         'position': pd.Series(range(1, len(MODELS) + 1), dtype='int64')})


def make_bundles(rng, recs, games):
    price = games.set_index('item_id')['list_price']
    priced = recs[(recs['model'] == BUNDLE_MODEL) & (recs['item_id'].map(price) > 0)]
    rows = []
    for user_id, picks in priced.groupby('user_id', sort=True):
        picks = picks.sort_values('rank')
        bundle_rank = 0
        for low, high in BUDGETS:
            discount = float(rng.choice([0.10, 0.15, 0.20, 0.25]))
            chosen, total = [], 0.0
            for r in picks.itertuples():
                cost = price[r.item_id]
                if (total + cost) * (1 - discount) <= high:
                    chosen.append(r)
                    total += cost
                if len(chosen) == 5:
                    break
            bundle_price = round(total * (1 - discount), 2)
            if len(chosen) < 3 or bundle_price < low:
                continue
            bundle_rank += 1
            rows.append({'user_id': user_id, 'model': BUNDLE_MODEL, 'bundle_rank': bundle_rank,
                         'item_ids': [r.item_id for r in chosen], 'list_total': round(total, 2),
                         'bundle_price': bundle_price, 'budget_low': low, 'budget_high': high,
                         'reasons': [r.reason_text for r in chosen]})
    return pd.DataFrame(rows)[TABLES['bundles'].column_names]


def make_metrics(rng, profile):
    groups = profile['eval_group'].value_counts()
    evaluated = int(groups.sum())
    sizes = {ALL_PLAYERS: evaluated, **{g: int(groups.get(g, 0)) for g in EVAL_GROUPS}}
    base = {POP: 0.08, GENRE: 0.10, ALS: 0.15, ALS_GEM: 0.14, BLEND: 0.145}
    als_params = {'option': 'preference_weight', 'rank': 64, 'alpha': 20, 'reg': 0.1}
    params = {POP: {}, GENRE: {}, ALS: als_params, ALS_GEM: {**als_params, 'gem_strength': 4},
              BLEND: {'k_weight': 10}}
    group_factor = {ALL_PLAYERS: 1.0, EVAL_GROUPS[0]: 0.8, EVAL_GROUPS[1]: 1.0, EVAL_GROUPS[2]: 1.2}
    set_factor = {'all': (1.0, 1.0), 'recommendable': (1.1, 0.9), 'bundle': (1.05, 0.85), 'strong': (0.9, 0.55),
                  'less_popular': (0.4, 0.17)}
    beyond = {POP: (0.02, 0.0, 2.5), GENRE: (0.05, 0.03, 3.2), ALS: (0.15, 0.10, 4.2), ALS_GEM: (0.20, 0.25, 5.0),
              BLEND: (0.12, 0.12, 4.0)}
    rows = []
    for model, split, k in itertools.product(MODELS, SPLITS, METRIC_KS):
        coverage, little, novelty = beyond[model]
        scale = (k / 10) ** 0.6
        little = round(little * (1 + 0.1 * rng.random()), 4)
        mid = round(min(1.0 - little, (0.15 + coverage) * (1 + 0.1 * rng.random())), 4)
        extra = {'catalog_coverage': round(min(1.0, coverage * scale * (1 + 0.1 * rng.random())), 4),
                 'popular_share': round(1.0 - little - mid, 4), 'mid_share': mid, 'little_known_share': little,
                 'novelty_bits': round(novelty + 0.3 * rng.random(), 4)}
        for answer_set, (hit_factor, size_factor) in set_factor.items():
            for group, size in sizes.items():
                answers = int(round(size * size_factor))
                hit = min(1.0, base[model] * scale * hit_factor * group_factor[group] * (0.9 + 0.2 * rng.random()))
                ndcg = hit * (0.55 - 0.05 * math.log(k / 10))
                rows.append({'run_id': RUN_ID, 'model': model, 'params': json.dumps(params[model], sort_keys=True),
                             'split': split, 'answer_set': answer_set, 'eval_group': group,
                             'answers': answers, 'k': k,
                             'hit_rate': round(hit, 4) if answers else None,
                             'ndcg': round(ndcg, 4) if answers else None, **extra})
    metrics = pd.DataFrame(rows)
    metrics[['hit_rate', 'ndcg']] = metrics[['hit_rate', 'ndcg']].astype('float64')
    return metrics[TABLES['metrics'].column_names]


def make_run_settings():
    return pd.DataFrame([{
        'run_id': RUN_ID, 'mode': 'mock', 'user_tier_low': TIER_EDGES[0], 'user_tier_high': TIER_EDGES[1],
        'min_split_played_games': MIN_SPLIT_PLAYED, 'eval_group_low': EVAL_EDGES[0], 'eval_group_high': EVAL_EDGES[1],
        'popularity_band_low': BAND_EDGES[0], 'popularity_band_high': BAND_EDGES[1],
        'demo_players_per_tier': None, 'exported_at': EXPORTED_AT}]).astype({'demo_players_per_tier': 'Int64'})


def make_tables(seed=SEED) -> dict:
    """Every contract table as a pandas frame; the same seed gives the same frames."""
    rng = np.random.default_rng(seed)
    games, popularity = make_games(rng)
    user_ids, library = make_library(rng, games, popularity)
    played = library[(library['play_status'] == 'played') & library['preference_label'].notna()]
    games['train_players'] = games['item_id'].map(played['item_id'].value_counts()).fillna(0).astype('int64')
    games['can_bundle'] = games['can_recommend'] & games['can_price']
    games['popularity_band'] = popularity_bands(games['train_players'], *BAND_EDGES)
    games['can_anchor'] = ((games['popularity_band'] == 'popular') & games['can_bundle']
                           & (games['list_price'].fillna(0) > 0))
    games = games[TABLES['games'].column_names]
    profile = make_profile(user_ids, library)
    genres = make_genres(library, games)
    recs = make_recommendations(rng, profile, library, games, genres)
    return {
        'player_profile': profile,
        'player_library': library[TABLES['player_library'].column_names],
        'player_genres': genres,
        'games': games,
        'models': make_models(),
        'recommendations': recs,
        'bundles': make_bundles(np.random.default_rng([seed, 1]), recs, games),  # own stream: bundle changes leave the rest alone
        'metrics': make_metrics(rng, profile),
        'run_settings': make_run_settings(),
    }


def write_mock_data(out_dir=MOCK_DATA_DIR, seed=SEED) -> Path:
    """Write every table to <out_dir>/<table>.parquet and check the folder against the contract."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in make_tables(seed).items():
        table = pa.Table.from_pandas(frame, schema=arrow_schema(name), preserve_index=False)
        pq.write_table(table.replace_schema_metadata(None), table_path(out_dir, name))
    problems = [p for found in validate_folder(out_dir).values() for p in found]
    if problems:
        raise ContractError(problems)
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=MOCK_DATA_DIR, help='output folder (default: app/mock_data)')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args(argv)
    out_dir = write_mock_data(args.out, args.seed)
    for name in TABLES:
        rows = pq.read_metadata(table_path(out_dir, name)).num_rows
        print(f'{name:16} {rows:6,} rows')
    print(f'Wrote {out_dir} (seed {args.seed}); all tables pass the contract.')


if __name__ == '__main__':
    main()
