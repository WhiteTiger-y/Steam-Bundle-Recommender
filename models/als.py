"""Implicit-feedback ALS: shared code for models/01_als.

Spark MLlib learns a few hidden taste numbers for every player and every game
from who liked what in training (Hu, Koren and Volinsky 2008). Scoring then
happens in numpy: a player's score for a game is the dot product of their
numbers, owned and non-recommendable games are skipped, and the top K go to
`evaluation/harness.py` like any other recommender.

Inputs are training-visible only: `features/preference_signals` for ratings and
`features/train_visible_interactions` (through the harness tables) for owned
games.
"""
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyspark.sql import Window, functions as F

RATING_OPTIONS = ('preference_weight', 'log_hours')


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------

def als_ratings(preferences, option, negative_value=0.0):
    """One rating per (player, game) for implicit ALS; Spark's confidence is 1 + alpha * |rating|.

    preference_weight: the 0-1 weight from cleaning/03 (explicit like 1.0, both
                       playtime signals 0.7, ... played with little evidence 0.15).
    log_hours:         log(1 + hours played), for played games.

    A rating of 0 is the same as no row for Spark, so owned-but-unplayed games and
    explicit negative reviews only count when negative_value > 0: they get
    -negative_value, which Spark reads as "preference 0, confidence
    1 + alpha * negative_value". Tune it together with alpha.
    """
    if option not in RATING_OPTIONS:
        raise ValueError(f'option must be one of {RATING_OPTIONS}')
    played = F.coalesce(F.col('playtime_min') > 0, F.lit(False))
    if option == 'preference_weight':
        positive = F.when(F.col('preference_weight') > 0, F.col('preference_weight'))
    else:
        positive = F.when(played, F.log1p(F.col('playtime_min') / 60.0))
    rating = positive
    if negative_value > 0:
        negative = F.lit(-float(negative_value))
        rating = (F.when(F.col('is_explicit_negative'), negative)
                  .when(positive.isNotNull(), positive)
                  .when(F.col('play_status') == 'unplayed', negative))
    return (preferences.select('user_id', 'item_id', rating.cast('float').alias('rating'))
            .filter(F.col('rating').isNotNull() & (F.col('rating') != 0)))


def model_name(run):
    """Readable result name, e.g. als_preference_weight_r64_a10 or ..._neg0.5."""
    name = f"als_{run['option']}_r{run['rank']}_a{run['alpha']:g}"
    return name + (f"_neg{run['negative']:g}" if run.get('negative') else '')


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class FactorModel:
    """User and game factors as numpy arrays, keyed by the pipeline's string IDs."""

    def __init__(self, user_ids, user_vecs, item_ids, item_vecs, params):
        self.user_ids = np.asarray(user_ids, dtype=object)
        self.user_vecs = np.asarray(user_vecs, dtype=np.float32)
        self.item_ids = np.asarray(item_ids, dtype=object)
        self.item_vecs = np.asarray(item_vecs, dtype=np.float32)
        self.params = params
        self.user_pos = {u: i for i, u in enumerate(self.user_ids)}
        self.item_pos = {g: i for i, g in enumerate(self.item_ids)}


def to_pandas(frame):
    """Spark -> pandas through a temporary Parquet folder: fast for millions of rows,
    and independent of Spark's Arrow transfer (which needs extra JVM flags on some Java versions)."""
    folder = Path(tempfile.mkdtemp(prefix='steam_als_'))
    try:
        frame.write.mode('overwrite').parquet(str(folder / 'data'))
        return pd.read_parquet(folder / 'data')
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def from_pandas(spark, pdf, schema, folder):
    """pandas -> Spark through Parquet in `folder` (kept, because Spark reads it lazily)."""
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    pdf.to_parquet(folder / 'part-0.parquet', index=False)
    return spark.read.schema(schema).parquet(str(folder))


def _factors(frame):
    pdf = to_pandas(frame)
    if pdf.empty:
        return np.array([], dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    return pdf['id'].to_numpy(np.int64), np.vstack(pdf['features'].to_numpy()).astype(np.float32)


def fit_als(ratings, rank=64, reg_param=0.05, alpha=10.0, max_iter=10, seed=42):
    """Train Spark's implicit ALS. Game group IDs are numeric app IDs, so they are the item index."""
    from pyspark.ml.recommendation import ALS
    users = ratings.select('user_id').distinct()
    users = users.withColumn('user_idx', (F.row_number().over(Window.orderBy('user_id')) - 1).cast('int')).cache()
    indexed = (ratings.join(users, 'user_id')
               .select('user_idx', F.col('item_id').cast('int').alias('item_idx'), 'rating').cache())
    if indexed.filter(F.col('item_idx').isNull()).limit(1).count():
        raise ValueError('Every item_id must be a numeric game group ID')
    started = time.time()
    model = ALS(rank=rank, regParam=reg_param, alpha=alpha, maxIter=max_iter, implicitPrefs=True,
                userCol='user_idx', itemCol='item_idx', ratingCol='rating', seed=seed,
                coldStartStrategy='nan', nonnegative=False).fit(indexed)
    idx_to_user = to_pandas(users).set_index('user_idx')['user_id']
    uid, uvec = _factors(model.userFactors)
    iid, ivec = _factors(model.itemFactors)
    params = {'rank': rank, 'reg_param': reg_param, 'alpha': alpha, 'max_iter': max_iter, 'seed': seed,
              'ratings': int(indexed.count()), 'train_seconds': round(time.time() - started, 1)}
    indexed.unpersist()
    users.unpersist()
    return FactorModel(idx_to_user.loc[uid].to_numpy(), uvec, [str(i) for i in iid], ivec, params)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_top_k(user_vecs, item_vecs, k, excluded_rows=None, excluded_cols=None, block=1024,
                item_multiplier=None):
    """Top-k columns per row of user_vecs @ item_vecs.T, skipping excluded (row, col) pairs.

    item_multiplier (one value per item column) scales positive scores before ranking,
    for the gem boost; scores at or below zero are left as they are.
    Returns (cols, scores), each of shape (n_users, k); missing slots have col -1.
    """
    n_users, n_items = len(user_vecs), len(item_vecs)
    k_eff = min(k, n_items)
    cols = np.full((n_users, k), -1, dtype=np.int64)
    scores = np.full((n_users, k), -np.inf, dtype=np.float32)
    if n_users == 0 or n_items == 0:
        return cols, scores
    if excluded_rows is None:
        excluded_rows = excluded_cols = np.array([], dtype=np.int64)
    order = np.argsort(excluded_rows, kind='stable')
    ex_rows, ex_cols = excluded_rows[order], excluded_cols[order]
    for start in range(0, n_users, block):
        stop = min(start + block, n_users)
        s = user_vecs[start:stop] @ item_vecs.T
        if item_multiplier is not None:
            s = np.where(s > 0, s * item_multiplier[None, :], s).astype(np.float32)
        lo, hi = np.searchsorted(ex_rows, [start, stop])
        s[ex_rows[lo:hi] - start, ex_cols[lo:hi]] = -np.inf
        top = np.argpartition(-s, k_eff - 1, axis=1)[:, :k_eff]
        top_s = np.take_along_axis(s, top, axis=1)
        rank = np.argsort(-top_s, axis=1, kind='stable')
        cols[start:stop, :k_eff] = np.take_along_axis(top, rank, axis=1)
        scores[start:stop, :k_eff] = np.take_along_axis(top_s, rank, axis=1)
    cols[~np.isfinite(scores)] = -1
    return cols, scores


def recommend(fm, users, candidates, owned, k, user_ids=None, user_vecs=None, work_dir=None, item_boost=None):
    """Top-k recommendable, unowned games per player as a Spark frame (user_id, item_id, rank, score).

    users:      user_id                players to recommend for
    candidates: item_id                games that may be recommended (the harness popularity table)
    owned:      user_id, item_id       games to skip (training-visible ownership)
    Games without ALS factors (nobody played them in training) cannot be scored;
    players without factors get no list and count as misses.
    Pass user_ids and user_vecs to score folded-in players instead of trained ones.
    work_dir holds the result as Parquet (a temporary folder when not given).
    item_boost: optional pandas Series of score multipliers indexed by item_id (missing = 1).
    """
    spark = users.sparkSession
    allowed = {r['item_id'] for r in candidates.select('item_id').collect()}
    cols = np.array([i for i, g in enumerate(fm.item_ids) if g in allowed], dtype=np.int64)
    item_ids, item_vecs = fm.item_ids[cols], fm.item_vecs[cols]
    if user_ids is None:
        wanted = [r['user_id'] for r in users.select('user_id').distinct().collect()]
        user_ids = np.asarray([u for u in wanted if u in fm.user_pos], dtype=object)
        user_vecs = fm.user_vecs[[fm.user_pos[u] for u in user_ids]] if len(user_ids) else np.zeros((0, 1), np.float32)
    row_of = pd.Series(np.arange(len(user_ids)), index=pd.Index(user_ids, dtype=object))
    col_of = pd.Series(np.arange(len(item_ids)), index=pd.Index(item_ids, dtype=object))
    ex = to_pandas(owned.select('user_id', 'item_id').join(users.select('user_id').distinct(), 'user_id'))
    ex = ex[ex['user_id'].isin(row_of.index) & ex['item_id'].isin(col_of.index)]
    multiplier = None
    if item_boost is not None:
        multiplier = item_boost.reindex(pd.Index(item_ids, dtype=object)).fillna(1.0).to_numpy(np.float32)
    top, scores = score_top_k(user_vecs, item_vecs, k,
                              row_of.loc[ex['user_id']].to_numpy(), col_of.loc[ex['item_id']].to_numpy(),
                              item_multiplier=multiplier)
    rows, ranks = np.nonzero(top >= 0)
    pdf = pd.DataFrame({'user_id': np.asarray(user_ids, dtype=object)[rows].astype(str),
                        'item_id': item_ids[top[rows, ranks]].astype(str),
                        'rank': (ranks + 1).astype('int32'), 'score': scores[rows, ranks].astype('float64')})
    schema = 'user_id string, item_id string, rank int, score double'
    return from_pandas(spark, pdf, schema, work_dir or tempfile.mkdtemp(prefix='steam_als_recs_'))


# ---------------------------------------------------------------------------
# New players without retraining
# ---------------------------------------------------------------------------

def fold_in(item_vecs, rows, ratings, reg_param, alpha):
    """One player's factors against fixed game factors, solved exactly as in
    Spark's implicit ALS user step: (YtY + sum c1*y*yT + reg*n_pos*I) x = sum (1+c1)*y over
    positive ratings, with c1 = alpha * |rating| (Spark's negative-rating extension)."""
    Y = np.asarray(item_vecs, dtype=np.float64)
    rank = Y.shape[1]
    A = Y.T @ Y
    b = np.zeros(rank)
    n_pos = 0
    for row, r in zip(rows, ratings):
        y = Y[row]
        c1 = alpha * abs(r)
        A += c1 * np.outer(y, y)
        if r > 0:
            b += (1.0 + c1) * y
            n_pos += 1
    A += reg_param * n_pos * np.eye(rank)
    if n_pos == 0:
        return np.zeros(rank, dtype=np.float32)
    return np.linalg.solve(A, b).astype(np.float32)


def fold_in_players(fm, history):
    """Factors for many players from pandas (user_id, item_id, rating); unknown games are ignored."""
    ids, vecs = [], []
    for uid, group in history.groupby('user_id', sort=True):
        pairs = [(fm.item_pos[g], r) for g, r in zip(group['item_id'], group['rating']) if g in fm.item_pos]
        ids.append(uid)
        vecs.append(fold_in(fm.item_vecs, [p for p, _ in pairs], [r for _, r in pairs],
                            fm.params['reg_param'], fm.params['alpha']))
    rank = fm.item_vecs.shape[1]
    return np.asarray(ids, dtype=object), (np.vstack(vecs) if vecs else np.zeros((0, rank), np.float32))


# ---------------------------------------------------------------------------
# Gem boost: a lift for games ALS has little data on, fading as data grows
# ---------------------------------------------------------------------------

def gem_multiplier(players, strength, k=100):
    """1 + strength * k / (players + k): large for games few players played, near 1 for popular ones."""
    players = np.asarray(players, dtype=np.float64)
    return 1.0 + strength * k / (players + k)


def gem_boost(popularity, strength, k=100):
    """Multiplier per game as a pandas Series indexed by item_id, from training players."""
    pdf = to_pandas(popularity.select('item_id', 'train_players'))
    return pd.Series(gem_multiplier(pdf['train_players'].to_numpy(), strength, k), index=pdf['item_id'].astype(object))


# ---------------------------------------------------------------------------
# Blend: ALS for players with history, popularity for new players
# ---------------------------------------------------------------------------

def blend_lists(als_recs, pop_recs, history, k_weight, k, depth=200, keep_parts=False):
    """Mix two ranked lists per player, trusting ALS more as the player's history grows.

    als_recs, pop_recs: user_id, item_id, rank (Spark). history: user_id, n (played games
    the model knows). Each list gives a rank score 1 (first) down to about 0 (rank `depth`),
    0 when the game is not in that list. blended = w * ALS + (1 - w) * popularity with
    w = n / (n + k_weight); k_weight 0 means pure ALS. Returns user_id, item_id, rank, score,
    plus als_part (w * ALS) and pop_part ((1 - w) * popularity) when keep_parts is True.
    """
    def scored(recs, name):
        return (recs.filter(F.col('rank') <= depth)
                .select('user_id', 'item_id', (1.0 - (F.col('rank') - 1) / float(depth)).alias(name)))
    both = (scored(als_recs, 's_als').join(scored(pop_recs, 's_pop'), ['user_id', 'item_id'], 'full')
            .fillna(0.0, subset=['s_als', 's_pop'])
            .join(history.select('user_id', F.col('n').cast('double').alias('n')), 'user_id', 'left')
            .fillna(0.0, subset=['n']))
    weight = F.lit(1.0) if k_weight <= 0 else F.col('n') / (F.col('n') + F.lit(float(k_weight)))
    order = Window.partitionBy('user_id').orderBy(F.desc('score'), 'item_id')
    parts = [F.col('als_part'), F.col('pop_part')] if keep_parts else []
    return (both.withColumn('als_part', weight * F.col('s_als'))
            .withColumn('pop_part', (1 - weight) * F.col('s_pop'))
            .withColumn('score', F.col('als_part') + F.col('pop_part'))
            .withColumn('rank', F.row_number().over(order)).filter(F.col('rank') <= k)
            .select('user_id', 'item_id', F.col('rank').cast('int').alias('rank'), 'score', *parts))


# ---------------------------------------------------------------------------
# Simulated new players (cold-player test)
# ---------------------------------------------------------------------------

def sample_players(tiers, users, min_played, fraction, seed=7):
    """Deterministic sample of `users` with at least `min_played` played training games."""
    bucket = F.conv(F.substring(F.sha2(F.concat_ws('|', 'user_id', F.lit(str(seed))), 256), 1, 8), 16, 10).cast('long')
    return (tiers.filter(F.col('train_played_games') >= min_played).select('user_id')
            .join(users.select('user_id'), 'user_id').distinct()
            .filter((bucket % 10000) < int(round(fraction * 10000))))


def keep_known_games(history, n, seed=11):
    """Keep `n` random positive-rated games per player (pandas user_id, item_id, rating).

    Only the model's signal shrinks: candidate filtering still skips every game the
    player owns, so results stay comparable with the full-history run.
    """
    positive = history[history['rating'] > 0].sort_values(['user_id', 'item_id'])
    shuffled = positive.sample(frac=1.0, random_state=seed)
    return shuffled.groupby('user_id', sort=False).head(n).sort_values(['user_id', 'item_id']).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Saving for the blend, bundles and the app
# ---------------------------------------------------------------------------

def save_model(spark, fm, recs, directory):
    """Write factors, top-K lists and settings under <run>/models/<name>/."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, ids, vecs in [('item', fm.item_ids, fm.item_vecs), ('user', fm.user_ids, fm.user_vecs)]:
        target = directory / f'{name}_factors'
        if target.exists():
            shutil.rmtree(target)
        target.mkdir()
        pd.DataFrame({f'{name}_id': ids.astype(str), 'features': list(vecs.astype('float64'))}) \
            .to_parquet(target / 'part-0.parquet', index=False)
    recs.write.mode('overwrite').parquet(str(directory / 'top_k'))
    (directory / 'params.json').write_text(json.dumps(fm.params, indent=2), encoding='utf-8')
    return directory


def load_model(spark, directory):
    directory = Path(directory)
    items = pd.read_parquet(directory / 'item_factors')
    users = pd.read_parquet(directory / 'user_factors')
    params = json.loads((directory / 'params.json').read_text(encoding='utf-8'))
    return FactorModel(users['user_id'], np.vstack(users['features']), items['item_id'],
                       np.vstack(items['features']), params)
