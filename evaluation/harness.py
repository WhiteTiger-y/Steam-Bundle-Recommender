"""Evaluation harness: one way to score every recommender on the frozen split.

A recommender hands over its top-K lists as a Spark frame with columns
``user_id, item_id, rank`` (rank 1 is the best). The harness then

- checks the lists: ranks 1..K without gaps or repeats, only recommendable
  games, never a game the player owns in training;
- scores them on five answer sets (all hidden games, recommendable hidden
  games, hidden games with a known price that a budgeted bundle could hold,
  strong hidden games, hidden games outside the popular band), overall and per
  evaluation group (3-9, 10-19, 20+ training games): hit rate@K (equal to
  recall@K with one hidden game per player) and NDCG@K;
- measures what is recommended: catalog coverage, the share of recommended
  games in each popularity band (``popularity_band_edges``: popular, mid,
  niche; ``little_known_share`` is the niche share) and novelty (mean -log2 of
  a game's share of training players).

A player the recommender returns nothing for counts as a miss; nobody is
dropped. Popularity is counted from training data only.
"""
import json
import math
from pathlib import Path

from pyspark.sql import Window, functions as F

from cleaning.common import read_report

ANSWER_SETS = ('all', 'recommendable', 'bundle', 'strong', 'less_popular')


def load_run(spark, run_dir):
    read = lambda path: spark.read.parquet(str(Path(run_dir) / path))
    return {
        'train': read('features/train_visible_interactions'),
        'targets': read('features/heldout_targets'),
        'genre_scores': read('features/user_genre_scores'),
        'game_popularity': read('features/game_popularity'),
        'tiers': read('features/user_tiers'),
        'groups': read('games/game_groups').withColumnRenamed('game_group_id', 'item_id'),
        'games_report': read_report(run_dir, '02_game_cleaning'),
    }


def item_popularity(train, groups):
    """Training players and owners for every recommendable game (zero when nobody in training has it)."""
    counts = train.groupBy('item_id').agg(
        F.sum((F.col('playtime_min') > 0).cast('long')).alias('train_players'),
        F.count('*').alias('train_owners'))
    return (groups.filter('can_recommend').select('item_id', 'genres_clean').join(counts, 'item_id', 'left')
            .fillna(0, subset=['train_players', 'train_owners']))


def popularity_order():
    return [F.desc('train_players'), F.desc('train_owners'), F.col('item_id').cast('bigint')]


def top_k_from_lists(user_lists, lists, owned, k):
    """Top-k unowned items per user from a ranked list.

    user_lists: user_id, list_id      which list each user reads
    lists:      list_id, item_id, ord  ord = 1, 2, ... without gaps within a list
    owned:      user_id, item_id       items to skip

    A user needs at most k + (owned items in the list) positions, so only those
    positions are expanded: no cross join of users and the whole catalog.
    """
    owned = owned.select('user_id', 'item_id').distinct()
    owned_in_list = (owned.join(user_lists, 'user_id').join(lists.select('list_id', 'item_id'), ['list_id', 'item_id'])
                     .groupBy('user_id').agg(F.count('*').alias('_owned')))
    sizes = lists.groupBy('list_id').agg(F.max('ord').alias('_size'))
    positions = (user_lists.join(owned_in_list, 'user_id', 'left').fillna(0, subset=['_owned'])
                 .join(sizes, 'list_id')
                 .withColumn('ord', F.explode(F.sequence(F.lit(1), F.least('_size', F.lit(k) + F.col('_owned'))))))
    candidates = positions.join(lists, ['list_id', 'ord']).join(owned, ['user_id', 'item_id'], 'left_anti')
    order = Window.partitionBy('user_id').orderBy('ord')
    return (candidates.withColumn('rank', F.row_number().over(order)).filter(F.col('rank') <= k)
            .select('user_id', 'item_id', 'rank'))


def global_popularity(users, popularity, owned, k):
    """Most-played recommendable games in training, skipping what the player owns."""
    ranked = popularity.withColumn('ord', F.row_number().over(Window.orderBy(*popularity_order())))
    lists = ranked.select(F.lit('all').alias('list_id'), 'item_id', 'ord')
    return top_k_from_lists(users.select('user_id', F.lit('all').alias('list_id')), lists, owned, k)


def main_genres(genre_scores):
    """Each player's most-played taste genre in training (largest exposure weight; ties by name)."""
    order = Window.partitionBy('user_id').orderBy(F.desc('exposure_weight'), 'genre')
    return (genre_scores.filter('played_games > 0').withColumn('_r', F.row_number().over(order))
            .filter('_r = 1').select('user_id', F.col('genre').alias('main_genre')))


def genre_popularity(users, popularity, genre_scores, owned, k):
    """Most-played games of the player's main genre, then the most-played games overall.

    Players without a genre profile get global popularity.
    """
    genres = [r[0] for r in genre_scores.select('genre').distinct().collect()]
    per_genre = (popularity.crossJoin(F.broadcast(genre_scores.select('genre').distinct()))
                 .withColumn('_in', F.array_contains('genres_clean', F.col('genre')).cast('int')))
    order = Window.partitionBy('genre').orderBy(F.desc('_in'), *popularity_order())
    lists = per_genre.select(F.col('genre').alias('list_id'), 'item_id',
                             F.row_number().over(order).alias('ord'))
    overall = popularity.withColumn('ord', F.row_number().over(Window.orderBy(*popularity_order()))) \
        .select(F.lit('__all__').alias('list_id'), 'item_id', 'ord')
    if '__all__' in genres:
        raise ValueError('A genre is literally called __all__')
    user_lists = (users.select('user_id').join(main_genres(genre_scores), 'user_id', 'left')
                  .select('user_id', F.coalesce('main_genre', F.lit('__all__')).alias('list_id')))
    return top_k_from_lists(user_lists, lists.unionByName(overall), owned, k)


def check_recommendations(recs, popularity, owned, k):
    """Fail on malformed lists."""
    if recs.filter((F.col('rank') < 1) | (F.col('rank') > k)).limit(1).count():
        raise AssertionError(f'Ranks must be between 1 and {k}')
    if recs.groupBy('user_id', 'rank').count().filter('count > 1').limit(1).count():
        raise AssertionError('A rank appears twice for one player')
    if recs.groupBy('user_id', 'item_id').count().filter('count > 1').limit(1).count():
        raise AssertionError('A game appears twice for one player')
    per_user = recs.groupBy('user_id').agg(F.count('*').alias('n'), F.max('rank').alias('m'))
    if per_user.filter('n != m').limit(1).count():
        raise AssertionError('Ranks must run 1, 2, ... without gaps')
    if recs.join(popularity, 'item_id', 'left_anti').limit(1).count():
        raise AssertionError('A recommended game is not recommendable')
    if recs.join(owned.select('user_id', 'item_id'), ['user_id', 'item_id']).limit(1).count():
        raise AssertionError('A recommended game is already owned in training')


def evaluate(recs, tables, popularity, split, ks, band_edges, model):
    """Metrics for one recommender on one split. `recs` must cover the split's players."""
    max_k = max(ks)
    owned = tables['train']
    check_recommendations(recs, popularity, owned, max_k)
    answers = (tables['targets'].filter(F.col('split') == split)
               .join(tables['tiers'].select('user_id', 'eval_group'), 'user_id', 'left')
               .join(recs.select('user_id', 'item_id', 'rank'), ['user_id', 'item_id'], 'left'))
    answer_flags = {'all': F.lit(True), 'recommendable': F.col('can_recommend'), 'bundle': F.col('can_bundle'),
                    'strong': F.col('strong_target'), 'less_popular': F.col('popularity_band') != 'popular'}
    metrics = []
    for group_col in [F.lit('all players'), F.col('eval_group')]:
        grouped = answers.withColumn('_group', group_col)
        aggregates = []
        for name, flag in answer_flags.items():
            aggregates.append(F.sum(flag.cast('long')).alias(f'{name}|n'))
            for k in ks:
                hit = (F.col('rank') <= k) & flag
                aggregates.append(F.sum(F.coalesce(hit, F.lit(False)).cast('long')).alias(f'{name}|hit@{k}'))
                gain = F.when(hit, 1.0 / F.log2(F.col('rank') + 1)).otherwise(0.0)
                aggregates.append(F.sum(gain).alias(f'{name}|ndcg@{k}'))
        for row in grouped.groupBy('_group').agg(*aggregates).collect():
            for name in ANSWER_SETS:
                n = row[f'{name}|n']
                entry = {'model': model, 'split': split, 'players': row['_group'], 'answer_set': name, 'answers': n}
                for k in ks:
                    entry[f'hit@{k}'] = row[f'{name}|hit@{k}'] / n if n else None
                    entry[f'ndcg@{k}'] = row[f'{name}|ndcg@{k}'] / n if n else None
                metrics.append(entry)
    split_users = answers.select('user_id').distinct()
    list_sizes = recs.groupBy('user_id').agg(F.count('*').alias('_n'))
    short_lists = (split_users.join(list_sizes, 'user_id', 'left')
                   .filter(F.coalesce('_n', F.lit(0)) < max_k).count())
    scored = recs.join(split_users, 'user_id').join(popularity.select('item_id', 'train_players'), 'item_id')
    n_players = owned.filter('playtime_min > 0').select('user_id').distinct().count()
    candidates = popularity.count()
    low, high = band_edges
    beyond = {}
    for k in ks:
        top = scored.filter(F.col('rank') <= k)
        row = top.agg(F.countDistinct('item_id').alias('items'),
                      F.avg((F.col('train_players') < low).cast('double')).alias('little'),
                      F.avg(((F.col('train_players') >= low) & (F.col('train_players') < high)).cast('double'))
                      .alias('mid'),
                      F.avg((F.col('train_players') >= high).cast('double')).alias('popular'),
                      F.avg(-F.log2((F.col('train_players') + 1) / F.lit(n_players + 1))).alias('novelty')).first()
        beyond[f'@{k}'] = {'catalog_coverage': row['items'] / candidates if candidates else None,
                           'popular_share': row['popular'], 'mid_share': row['mid'],
                           'little_known_share': row['little'], 'novelty_bits': row['novelty']}
    return {'model': model, 'split': split, 'ks': list(ks), 'players': split_users.count(),
            'players_with_short_lists': short_lists, 'recommendable_games': candidates,
            'popularity_band_edges': list(band_edges),
            'split_on_merged_ids': bool(tables['games_report']['games'].get('split_on_merged_ids')),
            'metrics': metrics, 'beyond_accuracy': beyond}


def reportable(result):
    """Results from a split built before twin app IDs were merged are for debugging only."""
    return result['split_on_merged_ids']


def save_result(run_dir, result):
    folder = Path(run_dir) / 'evaluation'
    folder.mkdir(exist_ok=True)
    path = folder / f"{result['model']}__{result['split']}.json"
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return path


def metrics_table(results, k):
    """Rows for a quick comparison: one per model, answer set and player group."""
    import pandas as pd
    rows = [{**{key: m[key] for key in ['model', 'players', 'answer_set', 'answers']},
             f'hit@{k}': m[f'hit@{k}'], f'ndcg@{k}': m[f'ndcg@{k}']}
            for result in results for m in result['metrics']]
    return pd.DataFrame(rows)


def ndcg_single(rank, k):
    """NDCG@k with one relevant item (reference value for tests)."""
    return 1 / math.log2(rank + 1) if rank is not None and rank <= k else 0.0
