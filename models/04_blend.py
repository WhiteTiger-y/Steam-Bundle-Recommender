# %% [markdown]
# # Blend: ALS for players with history, popularity for new players
#
# The cold-player test (`models/02_als_cold_start`) showed ALS needs about 10
# played games before it beats popularity. This notebook mixes the two lists per
# player, trusting ALS more as the player's history grows:
#
# `ALS weight = played games / (played games + K)`
#
# | Played games | K = 10 | ALS weight |
# |---|---|---|
# | 1 | 1 / 11 | 0.09 (mostly popularity) |
# | 10 | 10 / 20 | 0.50 |
# | 100 | 100 / 110 | 0.91 (mostly ALS) |
#
# Each list gives a rank score from 1 (first) down to 0 (rank `DEPTH`); the blend
# adds them with the weight and re-ranks. K = 0 is pure ALS. The content model can
# join later as a third list in the same way.
#
# Run after `models/01_als` (saved model) and, if you chose one, `models/03_gem_boost`
# (its strength is reused). Results are scored with `evaluation/harness.py`.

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
# ## 1. Load the run, the saved ALS model and each player's history

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    split, ks = config['eval_split'], config['eval_k']
    k = sorted(ks)[len(ks) // 2]
    spark = start_spark(config, 'SteamBlend')
    tables = harness.load_run(spark, run_dir)
    popularity = harness.item_popularity(tables['train'], tables['groups']).cache()
    users = tables['targets'].filter(F.col('split') == split).select('user_id').distinct().cache()
    history = tables['tiers'].select('user_id', F.col('train_played_games').alias('n'))
    fm = als.load_model(spark, run_dir / 'models' / 'als')
    gem_path = run_dir / 'models' / 'als_gem' / 'params.json'
    GEM_STRENGTH = json.loads(gem_path.read_text()).get('gem_strength', 0) if gem_path.exists() else 0
    boost = als.gem_boost(popularity, GEM_STRENGTH) if GEM_STRENGTH else None
    print('Run:', run_id, '| ALS:', als.model_name(fm.params), '| gem strength:', GEM_STRENGTH)

# %% [markdown]
# ## 2. Both lists, `DEPTH` games deep
#
# ALS (with the gem boost if one was chosen) and global popularity, both skipping
# owned games. A game missing from one list scores 0 on that side.

# %%
if __name__ == "__main__":
    DEPTH = 200
    max_k = max(ks)
    started = time.time()
    als_recs = als.recommend(fm, users, popularity, tables['train'], DEPTH, item_boost=boost,
                             work_dir=run_dir / 'models' / '_work' / 'blend_als').cache()
    pop_recs = harness.global_popularity(users, popularity, tables['train'], DEPTH).cache()
    print(f'ALS lists: {als_recs.count():,} rows | popularity lists: {pop_recs.count():,} rows '
          f'| {time.time() - started:.0f}s')

# %% [markdown]
# ## 3. Try several K on all evaluated players
#
# Hit rate at the middle K, overall and by evaluation group (training played
# games: 3-9, 10-19, 20+). Watch the 3-9 group: that is where popularity helps.

# %%
if __name__ == "__main__":
    K_WEIGHTS = [0, 2, 5, 10, 20, 40]
    rows = []
    for k_weight in K_WEIGHTS:
        name = f'blend_als_pop_K{k_weight:g}'
        recs = als.blend_lists(als_recs, pop_recs, history, k_weight, max_k, DEPTH).cache()
        result = harness.evaluate(recs, tables, popularity, split, ks, config['popularity_band_edges'], name)
        result['params'] = {'k_weight': k_weight, 'depth': DEPTH, 'gem_strength': GEM_STRENGTH, 'als': fm.params}
        harness.save_result(run_dir, result)
        for m in result['metrics']:
            if m['answer_set'] == 'all':
                rows.append({'K': k_weight, 'players': m['players'], f'hit@{k}': m[f'hit@{k}']})
        recs.unpersist()
        print(f'K = {k_weight}: done')
    table = pd.DataFrame(rows).pivot_table(index='K', columns='players', values=f'hit@{k}').round(4)
    print(table.to_string())

# %% [markdown]
# ## 4. New players: does the blend fix the cold start?
#
# The same stand-ins as the cold-player test (experienced players left out of
# training), folded in with only 1, 3, 5 or 10 known games. The blend uses the
# number of known games as the history. Compared with pure ALS and pure popularity
# on the same players. Takes a few minutes (one ALS retrain).

# %%
if __name__ == "__main__":
    COLD_CHECK = False   # True reruns the new-player check (about 10 minutes)
    CHECK_K = [0, 5, 10, 20]
    cold_rows = []
    if COLD_CHECK:
        stand_ins = als.sample_players(tables['tiers'], users, 10, 0.2).cache()
        sub_tables = dict(tables, targets=tables['targets'].join(stand_ins, 'user_id', 'left_semi'))
        ratings = als.als_ratings(spark.read.parquet(str(run_dir / 'features/preference_signals')),
                                  fm.params.get('option', 'preference_weight'), fm.params.get('negative', 0.0))
        cold = als.fit_als(ratings.join(stand_ins, 'user_id', 'left_anti'), rank=fm.params['rank'],
                           reg_param=fm.params['reg_param'], alpha=fm.params['alpha'],
                           max_iter=fm.params.get('max_iter', 10))
        known_all = als.to_pandas(ratings.join(stand_ins, 'user_id', 'left_semi'))
        cold_pop = harness.global_popularity(stand_ins, popularity, tables['train'], DEPTH).cache()
        for n in [1, 3, 5, 10]:
            known = als.keep_known_games(known_all, n)
            ids, vecs = als.fold_in_players(cold, known)
            cold_als = als.recommend(cold, stand_ins, popularity, tables['train'], DEPTH, user_ids=ids,
                                     user_vecs=vecs, item_boost=boost,
                                     work_dir=run_dir / 'models' / '_work' / f'blend_cold_{n}').cache()
            n_history = stand_ins.withColumn('n', F.lit(n))
            for k_weight in CHECK_K + ['popularity']:
                if k_weight == 'popularity':
                    recs, label = cold_pop.filter(F.col('rank') <= max_k), 'popularity'
                else:
                    recs, label = als.blend_lists(cold_als, cold_pop, n_history, k_weight, max_k, DEPTH), f'K={k_weight}'
                result = harness.evaluate(recs, sub_tables, popularity, split, ks, config['popularity_band_edges'], label)
                hit = next(m[f'hit@{k}'] for m in result['metrics']
                           if m['players'] == 'all players' and m['answer_set'] == 'all')
                cold_rows.append({'known games': n, 'model': label, f'hit@{k}': round(hit, 4)})
            print(f'{n} known games: done')
        cold_table = pd.DataFrame(cold_rows).pivot_table(index='known games', columns='model',
                                                         values=f'hit@{k}', sort=False)
        print(cold_table.to_string())

# %% [markdown]
# ## 5. Save the chosen blend
#
# Pick K from sections 3 and 4: the K that helps new players most while costing
# little overall. Set `CHOSEN_K` and rerun this cell. It writes
# `<run>/models/blend/top_k` (the evaluated lists) and `params.json`.

# %%
if __name__ == "__main__":
    CHOSEN_K = 10   # chosen on validation: near-best for all players, never clearly below Popular for new ones
    if CHOSEN_K is not None:
        out = run_dir / 'models' / 'blend'
        out.mkdir(parents=True, exist_ok=True)
        recs = als.blend_lists(als_recs, pop_recs, history, CHOSEN_K, max_k, DEPTH)
        recs.write.mode('overwrite').parquet(str(out / 'top_k'))
        (out / 'params.json').write_text(json.dumps({'k_weight': CHOSEN_K, 'depth': DEPTH,
                                                     'gem_strength': GEM_STRENGTH, 'als': fm.params}, indent=2))
        print('Saved:', out)

# %%
if __name__ == "__main__":
    spark.stop()
