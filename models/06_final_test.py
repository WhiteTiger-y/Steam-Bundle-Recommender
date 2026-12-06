# %% [markdown]
# # Final test: the five chosen models on the locked test games, once
#
# Every choice so far (alpha, gem strength, blend K) was made on the
# **validation** games. The **test** games were never looked at, so scoring on
# them now gives honest numbers for the slides. Run this once, after nothing
# else will change. If you change a model afterwards, the test numbers are no
# longer clean.
#
# Nothing is retrained: the saved ALS model, gem strength and blend K are reused
# exactly as chosen. The lists skip training games only, the same as every
# validation run, so test and validation numbers are comparable.
#
# Writes `<run>/evaluation/<model>__test.json` (picked up by `python -m app.export`)
# and a comparison table and chart in `<run>/models/final_test/`.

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
# ## 1. Load the run and the chosen models
#
# Set `RUN_TEST = True` on purpose; it stays False so a Run All by mistake does
# not use the test games.

# %%
if __name__ == "__main__":
    RUN_TEST = False
    SPLIT = 'test'
    DEPTH = 200
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    ks = config['eval_k']
    k = sorted(ks)[len(ks) // 2]
    max_k = max(ks)
    read_json = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
    already = sorted(p.name for p in (run_dir / 'evaluation').glob(f'*__{SPLIT}.json'))
    if already:
        print('Test results already exist (this would be a second look at the test games):', already)
    if not RUN_TEST:
        raise RuntimeError('RUN_TEST is False: set it to True on purpose to score the test games.')

    spark = start_spark(config, 'SteamFinalTest')
    tables = harness.load_run(spark, run_dir)
    popularity = harness.item_popularity(tables['train'], tables['groups']).cache()
    users = tables['targets'].filter(F.col('split') == SPLIT).select('user_id').distinct().cache()
    history = tables['tiers'].select('user_id', F.col('train_played_games').alias('n'))
    fm = als.load_model(spark, run_dir / 'models' / 'als')
    GEM_STRENGTH = read_json(run_dir / 'models' / 'als_gem' / 'params.json')['gem_strength']
    blend_params = read_json(run_dir / 'models' / 'blend' / 'params.json')
    K_WEIGHT = blend_params['k_weight']
    boost = als.gem_boost(popularity, GEM_STRENGTH)
    names = {
        'Popular': 'global_popularity',
        'Genre': 'genre_popularity',
        'ALS': als.model_name(fm.params),
        'ALS + gem': f'{als.model_name(fm.params)}_gem{GEM_STRENGTH:g}',
        'Blend': f'blend_als_pop_K{K_WEIGHT:g}',
    }
    print('Run:', run_id, '| test players:', f'{users.count():,}', '| models:', names)

# %% [markdown]
# ## 2. Build the lists and score them on the test games
#
# About 10 minutes.

# %%
if __name__ == "__main__":
    started = time.time()
    work = run_dir / 'models' / '_work'
    train = tables['train']
    pop_deep = harness.global_popularity(users, popularity, train, DEPTH).cache()
    als_deep = als.recommend(fm, users, popularity, train, DEPTH, item_boost=boost,
                             work_dir=work / 'test_als_gem').cache()
    builders = {
        'Popular': lambda: pop_deep.filter(F.col('rank') <= max_k),
        'Genre': lambda: harness.genre_popularity(users, popularity, tables['genre_scores'], train, max_k),
        'ALS': lambda: als.recommend(fm, users, popularity, train, max_k, work_dir=work / 'test_als'),
        'ALS + gem': lambda: als_deep.filter(F.col('rank') <= max_k),
        'Blend': lambda: als.blend_lists(als_deep, pop_deep, history, K_WEIGHT, max_k, DEPTH),
    }
    params = {'Popular': {}, 'Genre': {}, 'ALS': fm.params,
              'ALS + gem': dict(fm.params, gem_strength=GEM_STRENGTH), 'Blend': blend_params}
    results = {}
    for label, build in builders.items():
        recs = build().cache()
        result = harness.evaluate(recs, tables, popularity, SPLIT, ks, config['popularity_band_edges'],
                                  names[label])
        result['params'] = params[label]
        harness.save_result(run_dir, result)
        results[label] = result
        recs.unpersist()
        print(f'{label}: done ({time.time() - started:.0f}s)')

# %% [markdown]
# ## 3. Test vs validation
#
# Hit rate @20 per history group, plus what the lists contain. Validation
# numbers come from the earlier runs; similar numbers on both mean the choices
# were not tuned to luck.

# %%
if __name__ == "__main__":
    def summary(result):
        row = {}
        for m in result['metrics']:
            if m['answer_set'] == 'all':
                row[m['players']] = m[f'hit@{k}']
            if m['answer_set'] == 'all' and m['players'] == 'all players':
                row[f'ndcg@{k}'] = m[f'ndcg@{k}']
            if m['answer_set'] == 'less_popular' and m['players'] == 'all players':
                row['lesser-known hits'] = m[f'hit@{k}']
        beyond = result['beyond_accuracy'][f'@{k}']
        row.update({'mid share': beyond['mid_share'], 'niche share': beyond['little_known_share'],
                    'catalog used': beyond['catalog_coverage']})
        return row

    rows = []
    for label, result in results.items():
        rows.append({'model': label, 'split': 'test', **summary(result)})
        val = run_dir / 'evaluation' / f'{names[label]}__validation.json'
        if val.exists():
            rows.append({'model': label, 'split': 'validation', **summary(read_json(val))})
    order = ['model', 'split', '3-9', '10-19', '20+', 'all players', f'ndcg@{k}', 'lesser-known hits',
             'mid share', 'niche share', 'catalog used']
    table = pd.DataFrame(rows)[[c for c in order if c in pd.DataFrame(rows).columns]]
    pd.set_option('display.width', 200)
    print(f'hit@{k} and list contents')
    print(table.round(4).to_string(index=False))
    out = run_dir / 'models' / 'final_test'
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'final_test.csv', index=False)

# %%
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    test = table[table['split'] == 'test'].set_index('model')
    groups = ['3-9', '10-19', '20+', 'all players']
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.8 / len(test)
    for i, (label, row) in enumerate(test.iterrows()):
        ax.bar([g + i * width for g in range(len(groups))], [row[g] for g in groups], width, label=label)
    ax.set_xticks([g + 0.4 - width / 2 for g in range(len(groups))])
    ax.set_xticklabels(['3-9 games', '10-19 games', '20+ games', 'All players'])
    ax.set_ylabel(f'Hit rate @{k}')
    ax.set_title('Final test: hidden game found in the top 20')
    ax.set_ylim(0, max(test[groups].max()) * 1.25)
    ax.legend(ncol=len(test), loc='upper center', frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'final_test.png', dpi=150)
    print('Saved:', out)
    plt.show()

# %%
if __name__ == "__main__":
    spark.stop()
