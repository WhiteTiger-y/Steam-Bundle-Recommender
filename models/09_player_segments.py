# %% [markdown]
# # Player segments (proposal objective 3)
#
# Groups players by how they use their library, with k-means in Spark MLlib.
# Features per player, from **training-visible** interactions only (held-out
# games never enter):
#
# | Feature | Meaning |
# |---|---|
# | `library_games` | games owned (log scale for clustering) |
# | `hours` | total hours played (log scale for clustering) |
# | `backlog_share` | share of owned games never played |
# | `top_game_share` | share of all playtime spent in the most-played game (playtime concentration) |
# | `genre_<name>` | share of played games in each of the most common genres |
#
# Every feature is standardized before k-means. k is picked by silhouette score,
# and stability is checked by rerunning with other seeds (adjusted Rand index:
# 1 = the same groups every time). Players who own nothing, or never played
# anything they own, cannot be described by these features, so they get two
# fixed groups instead of a cluster.
#
# The groups describe this sample of Australian Steam users from 2016, not all
# Steam players.
#
# Writes `<run>/models/segments/`: `players.parquet` (user_id, segment, segment_name),
# `profiles.csv`, `k_selection.csv`, `summary.json` and `segments.png`.

# %%
import json
import sys
import time
from pathlib import Path

ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'config/local.example.json').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

from cleaning.common import find_run, load_config, start_spark
from models import als, insights

# %% [markdown]
# ## 1. Features per player

# %%
if __name__ == "__main__":
    TOP_GENRES = 8            # genre share columns
    K_RANGE = range(3, 9)     # k values tried
    CHOSEN_K = None           # None = best silhouette; set a number to override
    SEEDS = [1, 2, 3, 4, 5]   # stability reruns
    started = time.time()
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    spark = start_spark(config, 'SteamSegments')
    train = spark.read.parquet(str(run_dir / 'features/train_visible_interactions'))
    tiers = spark.read.parquet(str(run_dir / 'features/user_tiers'))

    played = train.filter(F.col('playtime_min') > 0)
    basics = train.groupBy('user_id').agg(
        F.count('*').alias('library_games'),
        F.sum((F.col('playtime_min') > 0).cast('long')).alias('played_games'),
        (F.sum('playtime_min') / 60.0).alias('hours'),
        F.max('playtime_min').alias('_top_min'),
        F.sum('playtime_min').alias('_all_min'))
    basics = (basics.withColumn('backlog_share', 1 - F.col('played_games') / F.col('library_games'))
              .withColumn('top_game_share', F.when(F.col('_all_min') > 0, F.col('_top_min') / F.col('_all_min'))
                          .otherwise(0.0))
              .drop('_top_min', '_all_min'))
    genre_rows = played.select('user_id', F.explode_outer('genres').alias('genre')).filter(F.col('genre').isNotNull())
    top_genres = [r.genre for r in genre_rows.groupBy('genre').count().orderBy(F.desc('count')).limit(TOP_GENRES).collect()]
    genre_cols = [f"genre_{g.replace(' ', '_').replace('-', '_')}" for g in top_genres]
    shares = (genre_rows.filter(F.col('genre').isin(top_genres)).groupBy('user_id').pivot('genre', top_genres).count()
              .fillna(0))
    for g, col in zip(top_genres, genre_cols):
        shares = shares.withColumnRenamed(g, col)
    features = (basics.filter(F.col('played_games') > 0).join(shares, 'user_id', 'left').fillna(0, subset=genre_cols))
    for col in genre_cols:
        features = features.withColumn(col, F.col(col) / F.col('played_games'))
    features = (features.withColumn('log_library', F.log1p('library_games'))
                .withColumn('log_hours', F.log1p('hours')).cache())
    n_players = features.count()
    print(f'Run {run_id} | {n_players:,} players with played games | genres: {top_genres}')

# %% [markdown]
# ## 2. Pick k (silhouette) and check stability

# %%
if __name__ == "__main__":
    inputs = ['log_library', 'log_hours', 'backlog_share', 'top_game_share', *genre_cols]
    assembled = VectorAssembler(inputCols=inputs, outputCol='raw').transform(features)
    scaled = (StandardScaler(inputCol='raw', outputCol='features', withMean=True, withStd=True)
              .fit(assembled).transform(assembled).select('user_id', 'features').cache())
    evaluator = ClusteringEvaluator(featuresCol='features', predictionCol='prediction')
    rows = []
    for k in K_RANGE:
        model = KMeans(k=k, seed=42, featuresCol='features', maxIter=40).fit(scaled)
        rows.append({'k': k, 'silhouette': evaluator.evaluate(model.transform(scaled))})
        print(f"k={k}: silhouette {rows[-1]['silhouette']:.3f}")
    k_table = pd.DataFrame(rows)
    k = CHOSEN_K or int(k_table.loc[k_table['silhouette'].idxmax(), 'k'])

    labels = lambda seed: (als.to_pandas(KMeans(k=k, seed=seed, featuresCol='features', maxIter=40).fit(scaled)
                                         .transform(scaled).select('user_id', 'prediction'))
                           .sort_values('user_id')['prediction'].to_numpy())
    base = labels(42)
    stability = [insights.adjusted_rand_index(base, labels(s)) for s in SEEDS]
    print(f'Chosen k = {k} | stability over {len(SEEDS)} other seeds: '
          f'mean ARI {np.mean(stability):.3f} (min {np.min(stability):.3f}) | {time.time() - started:.0f}s')

# %% [markdown]
# ## 3. Describe and name the segments
#
# Medians for library size and hours (a few huge libraries would distort a mean),
# means for the shares. Names compare each segment with all clustered players.

# %%
if __name__ == "__main__":
    final = KMeans(k=k, seed=42, featuresCol='features', maxIter=40).fit(scaled)
    assigned = final.transform(scaled).select('user_id', F.col('prediction').alias('cluster'))
    pdf = als.to_pandas(features.join(assigned, 'user_id').select(
        'user_id', 'cluster', 'library_games', 'played_games', 'hours', 'backlog_share', 'top_game_share', *genre_cols))
    describe = lambda frame: pd.Series({
        'players': len(frame), 'library_games': frame['library_games'].median(), 'hours': frame['hours'].median(),
        'backlog_share': frame['backlog_share'].mean(), 'top_game_share': frame['top_game_share'].mean(),
        **{c: frame[c].mean() for c in genre_cols}})
    profile = pdf.groupby('cluster').apply(describe)
    overall = describe(pdf)
    names = insights.name_segments(profile, overall, genre_cols)
    profile.insert(0, 'segment_name', profile.index.map(names))
    profile = profile.sort_values('players', ascending=False)
    pd.set_option('display.width', 220)
    print(profile.round(3).to_string())

# %% [markdown]
# ## 4. Add the two fixed groups and save

# %%
if __name__ == "__main__":
    tiers_pdf = als.to_pandas(tiers.select('user_id', 'train_owned_games', 'train_played_games'))
    clustered = pdf[['user_id', 'cluster']].assign(segment=lambda d: 'S' + (d['cluster'] + 1).astype(str),
                                                   segment_name=lambda d: d['cluster'].map(names))
    rest = tiers_pdf[~tiers_pdf['user_id'].isin(clustered['user_id'])].copy()
    rest['segment'] = np.where(rest['train_owned_games'] == 0, 'EMPTY', 'UNPLAYED')
    rest['segment_name'] = np.where(rest['train_owned_games'] == 0, 'Empty library', 'Owns games, never played')
    players = pd.concat([clustered[['user_id', 'segment', 'segment_name']],
                         rest[['user_id', 'segment', 'segment_name']]], ignore_index=True)
    out = run_dir / 'models' / 'segments'
    out.mkdir(parents=True, exist_ok=True)
    players.to_parquet(out / 'players.parquet', index=False)
    profile.assign(segment='S' + (profile.index + 1).astype(str)).to_csv(out / 'profiles.csv')
    k_table.to_csv(out / 'k_selection.csv', index=False)
    sizes = players.groupby(['segment', 'segment_name']).size().rename('players').reset_index()
    sizes['share'] = sizes['players'] / sizes['players'].sum()
    summary = {'run_id': run_id, 'k': k, 'silhouette': float(k_table.set_index('k').loc[k, 'silhouette']),
               'stability_ari_mean': float(np.mean(stability)), 'stability_ari_min': float(np.min(stability)),
               'features': inputs, 'genres': top_genres, 'clustered_players': int(n_players),
               'segments': sizes.to_dict(orient='records')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(sizes.sort_values('players', ascending=False).to_string(index=False))

# %% [markdown]
# ## 5. Do recommendations differ by segment?
#
# Uses the saved app lists (`models/05_recommendations`) if they exist: for the
# final blend, the share of hidden-gem picks per segment.

# %%
if __name__ == "__main__":
    recs_dir = run_dir / 'models' / 'recommendations'
    chosen_path = run_dir / 'models' / 'chosen_models.json'
    if recs_dir.exists() and chosen_path.exists():
        chosen = json.loads(chosen_path.read_text(encoding='utf-8'))
        default = next(m['model'] for m in chosen['models'] if m.get('default'))
        recs = pd.read_parquet(recs_dir, columns=['user_id', 'model', 'reason_type'])
        recs = recs[recs['model'] == default].merge(players, on='user_id')
        mix = (recs.groupby('segment_name')['reason_type'].value_counts(normalize=True).unstack(fill_value=0)
               .round(3))
        print(f'Reason mix of the {default} lists by segment')
        print(mix.to_string())
        mix.to_csv(out / 'reason_mix_by_segment.csv')
    else:
        print('No saved recommendations yet: run models/05_recommendations first for this section.')

# %%
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={'width_ratios': [1, 1.6]})
    left.plot(k_table['k'], k_table['silhouette'], marker='o')
    left.axvline(k, color='grey', linestyle='--')
    left.set_xlabel('k (number of segments)')
    left.set_ylabel('Silhouette (higher = clearer groups)')
    left.set_title('Choosing k')
    ordered = sizes.sort_values('players')
    right.barh(ordered['segment'] + ': ' + ordered['segment_name'], ordered['share'])
    right.set_xlabel('Share of players')
    right.set_title('Player segments')
    fig.tight_layout()
    fig.savefig(out / 'segments.png', dpi=150)
    print('Saved:', out, f'| {time.time() - started:.0f}s')
    plt.show()

# %%
if __name__ == "__main__":
    spark.stop()
