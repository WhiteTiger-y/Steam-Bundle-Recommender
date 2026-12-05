# %% [markdown]
# # Cold-player test: how good is ALS for a brand-new player?
#
# Every evaluated player has at least three played games in training, so the
# evaluation has no truly new players. This notebook fakes them:
#
# 1. Pick a sample of experienced players (at least `MIN_PLAYED` played games) as stand-ins.
# 2. Retrain ALS **without them**, so the model has never seen them, like real new players.
# 3. Pretend we only know 1, 3, 5 or 10 of their played games (and finally all of them),
#    and place each player with the fold-in trick: game numbers stay fixed, only the
#    player's numbers are solved. No retraining.
# 4. Score every version with `evaluation/harness.py` on the stand-ins' validation games,
#    next to global popularity on the same players.
#
# Only the model's signal shrinks: candidate filtering still skips every game a player
# owns, so all rows compare directly. The result shows from how many known games ALS
# beats popularity, which tells the blend how far to trust ALS for players with little history.
#
# Run after `models/01_als` (it reuses that notebook's best settings). Results go to
# `<run>/models/als_cold_start/`, not to `<run>/evaluation/`, because they cover only the
# sample of stand-in players.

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
# ## 1. Load the run and the best ALS settings
#
# The settings come from `<run>/models/als/params.json`, written by `models/01_als`.

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    split, ks = config['eval_split'], config['eval_k']
    k = sorted(ks)[len(ks) // 2]
    spark = start_spark(config, 'SteamALSColdStart')
    tables = harness.load_run(spark, run_dir)
    preferences = spark.read.parquet(str(run_dir / 'features/preference_signals'))
    popularity = harness.item_popularity(tables['train'], tables['groups']).cache()
    users = tables['targets'].filter(F.col('split') == split).select('user_id').distinct().cache()
    params_path = run_dir / 'models' / 'als' / 'params.json'
    best = json.loads(params_path.read_text()) if params_path.exists() else {}
    if not best:
        print('No saved ALS settings; run models/01_als first. Using the defaults.')
    setting = {key: best.get(key, default) for key, default in
               [('option', 'preference_weight'), ('rank', 64), ('reg_param', 0.05), ('alpha', 10),
                ('negative', 0.0), ('max_iter', 10)]}
    print('Run:', run_id, '| split:', split, '| K:', ks, '| settings:', setting)

# %% [markdown]
# ## 2. Pick the stand-in players
#
# Evaluated players with at least `MIN_PLAYED` played training games; a fixed
# `FRACTION` of them, chosen by a hash of the player ID so every run picks the same players.

# %%
if __name__ == "__main__":
    MIN_PLAYED, FRACTION = 10, 0.2
    KNOWN_GAMES = [1, 3, 5, 10]
    stand_ins = als.sample_players(tables['tiers'], users, MIN_PLAYED, FRACTION).cache()
    print(f'Stand-in players: {stand_ins.count():,} of {users.count():,} evaluated players')
    sub_tables = dict(tables, targets=tables['targets'].join(stand_ins, 'user_id', 'left_semi'))

# %% [markdown]
# ## 3. Retrain ALS without the stand-ins
#
# Same settings as the best run in `models/01_als`, trained on everyone else.

# %%
if __name__ == "__main__":
    ratings = als.als_ratings(preferences, setting['option'], setting['negative'])
    fm = als.fit_als(ratings.join(stand_ins, 'user_id', 'left_anti'), rank=setting['rank'],
                     reg_param=setting['reg_param'], alpha=setting['alpha'], max_iter=setting['max_iter'])
    leaked = sum(u in fm.user_pos for u in [r['user_id'] for r in stand_ins.limit(1000).collect()])
    assert leaked == 0, 'A stand-in player was in the training data'
    history = als.to_pandas(ratings.join(stand_ins, 'user_id', 'left_semi'))
    print(f"Trained in {fm.params['train_seconds']}s without the stand-ins | their ratings: {len(history):,}")

# %% [markdown]
# ## 4. Fold in with 1, 3, 5, 10 and all known games, and score
#
# Each version is scored on the stand-ins only. "all" folds in every training game
# the player has: the best this model can do for these players without retraining.

# %%
if __name__ == "__main__":
    max_k = max(ks)
    rows, results = [], []

    def record(label, known, result):
        for m in result['metrics']:
            if m['players'] == 'all players':
                rows.append({'version': label, 'known_games': known, 'answer_set': m['answer_set'],
                             'players': m['answers'], f'hit@{k}': m.get(f'hit@{k}'), f'ndcg@{k}': m.get(f'ndcg@{k}')})
        results.append(result)

    pop_recs = harness.global_popularity(stand_ins, popularity, tables['train'], max_k)
    record('popularity', 'any',
           harness.evaluate(pop_recs, sub_tables, popularity, split, ks, config['popularity_band_edges'],
                            'global_popularity_stand_ins'))
    for n in KNOWN_GAMES + ['all']:
        started = time.time()
        known = history if n == 'all' else als.keep_known_games(history, n)
        ids, vecs = als.fold_in_players(fm, known)
        recs = als.recommend(fm, stand_ins, popularity, tables['train'], max_k, user_ids=ids, user_vecs=vecs,
                             work_dir=run_dir / 'models' / '_work' / f'cold_{n}')
        record(f'ALS, {n} known', n,
               harness.evaluate(recs, sub_tables, popularity, split, ks, config['popularity_band_edges'],
                                f'als_fold_in_{n}'))
        print(f'{n} known games: folded {len(ids):,} players in {time.time() - started:.0f}s')

# %% [markdown]
# ## 5. Results
#
# Hit rate at the middle K by how many games ALS knows about the player, next to
# popularity on the same players (popularity ignores history, so it is one number).

# %%
if __name__ == "__main__":
    table = pd.DataFrame(rows)
    summary = table[table['answer_set'].isin(['all', 'strong', 'less_popular'])] \
        .pivot_table(index='version', columns='answer_set', values=f'hit@{k}', sort=False).round(4)
    print(summary.to_string())

    out = run_dir / 'models' / 'als_cold_start'
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'cold_start.csv', index=False)
    (out / 'results.json').write_text(json.dumps({'run_id': run_id, 'split': split, 'k': k, 'settings': setting,
                                                  'stand_ins': int(stand_ins.count()), 'min_played': MIN_PLAYED,
                                                  'fraction': FRACTION, 'results': results}, indent=2, default=str))

    import matplotlib.pyplot as plt
    als_rows = table[(table['answer_set'] == 'all') & (table['version'] != 'popularity')]
    pop_hit = table[(table['answer_set'] == 'all') & (table['version'] == 'popularity')][f'hit@{k}'].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [str(v) for v in als_rows['known_games']]
    ax.plot(labels, als_rows[f'hit@{k}'], marker='o', label='ALS (folded in)')
    ax.axhline(pop_hit, linestyle='--', color='grey', label='Popularity')
    ax.set_xlabel('Games ALS knows about the player')
    ax.set_ylabel(f'Hit rate @{k}')
    ax.set_title('ALS for new players (validation, stand-in players)')
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'cold_start.png', dpi=150)
    print('Saved:', out)
    plt.show()

# %%
if __name__ == "__main__":
    spark.stop()
