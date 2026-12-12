# %% [markdown]
# # ALS: learn each player's taste from who liked what
#
# Implicit-feedback ALS (Spark MLlib) gives every player and every game a few
# hidden taste numbers, learned from training data only. A player's score for a
# game is how well their numbers match; the best unowned, recommendable games
# become the player's list. The whiteboard page "How ALS works" walks through
# the idea with a 4-player example.
#
# Every run here is scored by `evaluation/harness.py` on the same split as the
# popularity baselines, so the numbers compare directly. **The bar to beat:
# global popularity (hit@20 0.264 on validation in the full run).**
#
# Tune on validation; the test split is used once, for the final table.
#
# | Setting | What it controls |
# |---|---|
# | `option` | what fills the table: the 0-1 `preference_weight` from cleaning/03, or log(1 + hours) |
# | `rank` | taste numbers per player and game |
# | `reg_param` | keeps the numbers small so a few games don't dominate |
# | `alpha` | how much a played game outweighs a blank (confidence = 1 + alpha x rating) |
# | `negative` | 0 = ignore unplayed games and negative reviews; > 0 = count them as weak "no" |
#
# If Spark runs out of memory on the full run, set `"driver_memory": "4g"` (or
# more) in `config/local.json`.

# %%
import json
import sys
import time
from pathlib import Path

ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'config/local.example.json').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from pyspark.sql import functions as F

from cleaning.common import find_run, load_config, start_spark
from evaluation import harness
from models import als

# %% [markdown]
# ## 1. Load the frozen run
#
# Same run, split and K as `evaluation/01_popularity_baselines`. Ratings come
# from `features/preference_signals` (training-visible only).

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    split, ks = config['eval_split'], config['eval_k']
    print('Run:', run_id, '| split:', split, '| K:', ks)
    spark = start_spark(config, 'SteamALS')
    tables = harness.load_run(spark, run_dir)
    preferences = spark.read.parquet(str(run_dir / 'features/preference_signals'))
    popularity = harness.item_popularity(tables['train'], tables['groups']).cache()
    users = tables['targets'].filter(F.col('split') == split).select('user_id').distinct().cache()
    print(f'Players: {users.count():,} | recommendable games: {popularity.count():,}')

# %% [markdown]
# ## 2. What goes into the table
#
# One row per (player, game) with a positive rating. `preference_weight` keeps
# every played game (low evidence still gets 0.15); `log_hours` grows with
# playtime, so long games weigh more. Owned-but-unplayed games are left out
# unless a run sets `negative`.

# %%
if __name__ == "__main__":
    for option in als.RATING_OPTIONS:
        r = als.als_ratings(preferences, option)
        print(option, r.agg(F.count('*').alias('rows'), F.countDistinct('user_id').alias('players'),
                            F.countDistinct('item_id').alias('games'),
                            F.round(F.avg('rating'), 3).alias('mean_rating')).first().asDict())

# %% [markdown]
# ## 3. Choose the runs
#
# Start with one run to get a first number. On Monday, uncomment the grid:
# both rating options with several alphas, keep the best, then try `negative`.

# %%
if __name__ == "__main__":
    RUNS = [
        dict(option='preference_weight', rank=64, reg_param=0.05, alpha=20, negative=0.0),  # chosen (grid below)
    ]
    # RUNS = [dict(option=o, rank=64, reg_param=0.05, alpha=a, negative=0.0)
    #         for o in als.RATING_OPTIONS for a in [5, 10, 20, 40]]
    # RUNS = [dict(option='preference_weight', rank=64, reg_param=0.05, alpha=10, negative=n) for n in [0.0, 0.5]]
    MAX_ITER = 10

# %% [markdown]
# ## 4. Train, recommend, score
#
# For each run: train ALS on all training ratings, take each evaluated player's
# top K recommendable games they don't own, and score the lists with the
# harness. Each result is saved to `<run>/evaluation/<model>__<split>.json`.

# %%
if __name__ == "__main__":
    max_k = max(ks)
    results, models = [], {}
    for run in RUNS:
        name = als.model_name(run)
        started = time.time()
        ratings = als.als_ratings(preferences, run['option'], run['negative'])
        fm = als.fit_als(ratings, rank=run['rank'], reg_param=run['reg_param'], alpha=run['alpha'], max_iter=MAX_ITER)
        fm.params.update(run)
        recs = als.recommend(fm, users, popularity, tables['train'], max_k,
                             work_dir=run_dir / 'models' / '_work' / name).cache()
        result = harness.evaluate(recs, tables, popularity, split, ks, config['popularity_band_edges'], name)
        result['params'] = fm.params
        harness.save_result(run_dir, result)
        overall = next(m for m in result['metrics'] if m['players'] == 'all players' and m['answer_set'] == 'all')
        print(f"{name}: hit@20 {overall.get('hit@20')} | trained in {fm.params['train_seconds']}s "
              f"| total {time.time() - started:.0f}s")
        results.append(result)
        models[name] = (fm, recs)

# %% [markdown]
# ## 5. Compare with the baselines
#
# Hit rate and NDCG at the middle K for every answer set and player group,
# next to the popularity baselines saved by `evaluation/01`. Then coverage,
# the share of popular / mid / niche games (`popularity_band_edges`) and
# novelty: popularity recommends almost nothing beyond the hits.

# %%
if __name__ == "__main__":
    k = sorted(ks)[len(ks) // 2]
    baselines = [json.loads((run_dir / 'evaluation' / f'{m}__{split}.json').read_text())
                 for m in ['global_popularity', 'genre_popularity']
                 if (run_dir / 'evaluation' / f'{m}__{split}.json').exists()]
    table = harness.metrics_table(baselines + results, k)
    pd.set_option('display.width', 200)
    print(table[table['answer_set'].isin(['all', 'strong'])]
          .pivot_table(index=['answer_set', 'players'], columns='model', values=f'hit@{k}').round(4).to_string())
    print(json.dumps({r['model']: r['beyond_accuracy'][f'@{k}'] for r in baselines + results}, indent=2))

# %% [markdown]
# ## 6. Save the best run for the blend, the bundles and the app
#
# The best run by hit@K (all answers, all players) is written to
# `<run>/models/als/`:
#
# - `item_factors`, `user_factors`, `params.json`: the model (folded-in players reuse the game factors);
# - `top_k`: the evaluated lists (top `max(eval_k)`, training-visible ownership skipped);
# - `bundle_candidates`: a longer list (top `CANDIDATE_K`) per evaluated player for
#   the bundle step, skipping **every** owned game (hidden ones too, as a real offer
#   must), with `popularity_band`, `can_bundle`, `can_anchor` and `list_price` from
#   `features/game_popularity`. A "1 popular + 2 lesser-known" bundle takes its
#   anchor from `can_anchor` rows and the rest from `mid` / `niche` rows with `can_bundle`.

# %%
if __name__ == "__main__":
    SAVE_BEST = True
    CANDIDATE_K = 200
    if SAVE_BEST and results:
        def overall_hit(result):
            return next(m[f'hit@{k}'] for m in result['metrics']
                        if m['players'] == 'all players' and m['answer_set'] == 'all')
        best = max(results, key=overall_hit)
        fm, recs = models[best['model']]
        out = als.save_model(spark, fm, recs, run_dir / 'models' / 'als')
        owned_all = spark.read.parquet(str(run_dir / 'features/game_interactions_full')).select('user_id', 'item_id')
        bands = tables['game_popularity'].select('item_id', 'popularity_band', 'can_bundle', 'can_anchor', 'list_price')
        candidates = (als.recommend(fm, users, popularity, owned_all, CANDIDATE_K,
                                    work_dir=run_dir / 'models' / '_work' / 'candidates')
                      .join(bands, 'item_id', 'left').withColumn('model', F.lit(best['model'])))
        candidates.write.mode('overwrite').parquet(str(out / 'bundle_candidates'))
        print('Best:', best['model'], '->', out)
        (spark.read.parquet(str(out / 'bundle_candidates')).groupBy('popularity_band')
         .agg(F.count('*').alias('candidates'), F.sum(F.col('can_anchor').cast('long')).alias('anchors'),
              F.sum(F.col('can_bundle').cast('long')).alias('bundleable'))
         .orderBy('popularity_band').show())
    spark.stop()
