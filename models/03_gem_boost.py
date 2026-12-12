# %% [markdown]
# # Gem boost: give lesser-known games a fair chance
#
# ALS learns little about games few players have played, so they almost never
# reach a top-20 list (in the full run, 98% of ALS's top 20 are popular games).
# The gem boost multiplies a game's ALS score by a lift that **fades as the game
# gets more players**:
#
# `multiplier = 1 + strength x k / (training players + k)`
#
# | Training players | Multiplier (strength 0.5, k = 100) |
# |---|---|
# | 0 | 1.50 |
# | 100 | 1.25 |
# | 1,000 | 1.05 |
# | 10,000 | 1.005 |
#
# Games ALS has little data on get a lift; once a game has enough players, the
# model decides alone. Games nobody played in training have no ALS factors and
# stay out of reach: the content model covers those.
#
# This notebook reuses the saved best ALS model (`<run>/models/als/`, written by
# `models/01_als`), tries several strengths, scores each with the harness, and
# draws the trade-off between accuracy and the share of lesser-known games.

# %%
import json
import sys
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
# ## 1. Load the run and the saved ALS model

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    split, ks = config['eval_split'], config['eval_k']
    k = sorted(ks)[len(ks) // 2]
    spark = start_spark(config, 'SteamGemBoost')
    tables = harness.load_run(spark, run_dir)
    popularity = harness.item_popularity(tables['train'], tables['groups']).cache()
    users = tables['targets'].filter(F.col('split') == split).select('user_id').distinct().cache()
    fm = als.load_model(spark, run_dir / 'models' / 'als')
    print('Run:', run_id, '| ALS model:', {key: fm.params.get(key) for key in ['option', 'rank', 'alpha', 'negative']})

# %% [markdown]
# ## 2. Try several strengths
#
# Strength 0 is plain ALS. `K_FADE` is the number of training players at which
# the lift has halved (100 = the edge between niche and mid games).

# %%
if __name__ == "__main__":
    STRENGTHS = [0, 4, 8, 16]
    K_FADE = 100
    max_k = max(ks)
    base = als.model_name(fm.params) if 'option' in fm.params else 'als'
    rows, results = [], {}
    for strength in STRENGTHS:
        boost = als.gem_boost(popularity, strength, K_FADE) if strength else None
        recs = als.recommend(fm, users, popularity, tables['train'], max_k, item_boost=boost,
                             work_dir=run_dir / 'models' / '_work' / f'gem_{strength:g}')
        name = f'{base}_gem{strength:g}' if strength else base
        result = harness.evaluate(recs, tables, popularity, split, ks, config['popularity_band_edges'], name)
        result['params'] = dict(fm.params, gem_strength=strength, gem_k=K_FADE)
        harness.save_result(run_dir, result)
        overall = {m['answer_set']: m for m in result['metrics'] if m['players'] == 'all players'}
        beyond = result['beyond_accuracy'][f'@{k}']
        rows.append({'strength': strength, f'hit@{k}': overall['all'][f'hit@{k}'],
                     f'hit@{k} strong': overall['strong'][f'hit@{k}'],
                     f'hit@{k} less popular': overall['less_popular'][f'hit@{k}'],
                     'popular share': beyond['popular_share'], 'mid share': beyond['mid_share'],
                     'niche share': beyond['little_known_share'], 'coverage': beyond['catalog_coverage'],
                     'novelty bits': beyond['novelty_bits']})
        results[strength] = result
        print(f"strength {strength:g}: hit@{k} {rows[-1][f'hit@{k}']:.4f} | "
              f"mid {beyond['mid_share']:.3f} | niche {beyond['little_known_share']:.4f}")

# %% [markdown]
# ## 3. The trade-off
#
# Each point is one strength: accuracy (hit@K on all hidden games) against the
# share of mid and niche games in the top K. Look for the point where the gem
# share rises a lot while accuracy drops only a little.

# %%
if __name__ == "__main__":
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    out = run_dir / 'models' / 'gem_boost'
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'gem_boost.csv', index=False)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lesser = table['mid share'] + table['niche share']
    ax.plot(lesser, table[f'hit@{k}'], marker='o')
    for x, y, s in zip(lesser, table[f'hit@{k}'], table['strength']):
        ax.annotate(f'strength {s:g}', (x, y), textcoords='offset points', xytext=(6, 6), fontsize=9)
    pop = json.loads((run_dir / 'evaluation' / f'global_popularity__{split}.json').read_text()) \
        if (run_dir / 'evaluation' / f'global_popularity__{split}.json').exists() else None
    if pop:
        pop_hit = next(m[f'hit@{k}'] for m in pop['metrics'] if m['players'] == 'all players' and m['answer_set'] == 'all')
        ax.axhline(pop_hit, linestyle='--', color='grey', label='Popularity')
        ax.legend()
    ax.set_xlabel(f'Share of mid and niche games in the top {k}')
    ax.set_ylabel(f'Hit rate @{k}')
    ax.set_title('Gem boost: accuracy vs lesser-known games (validation)')
    fig.tight_layout()
    fig.savefig(out / 'gem_boost.png', dpi=150)
    print('Saved:', out)
    plt.show()

# %% [markdown]
# ## 4. Save bundle candidates at the chosen strength
#
# After reading the curve, set `CHOSEN_STRENGTH` and rerun this cell. It writes
# `<run>/models/als_gem/bundle_candidates` in the same format as
# `models/als/bundle_candidates`: top `CANDIDATE_K` per player, every owned game
# skipped, with `popularity_band`, `can_bundle`, `can_anchor` and `list_price`.

# %%
if __name__ == "__main__":
    CHOSEN_STRENGTH = 4   # chosen on validation: -2.3 points hit@20, ~3x lesser-known hits
    CANDIDATE_K = 200
    if CHOSEN_STRENGTH is not None:
        boost = als.gem_boost(popularity, CHOSEN_STRENGTH, K_FADE)
        owned_all = spark.read.parquet(str(run_dir / 'features/game_interactions_full')).select('user_id', 'item_id')
        bands = tables['game_popularity'].select('item_id', 'popularity_band', 'can_bundle', 'can_anchor', 'list_price')
        candidates = (als.recommend(fm, users, popularity, owned_all, CANDIDATE_K, item_boost=boost,
                                    work_dir=run_dir / 'models' / '_work' / 'gem_candidates')
                      .join(bands, 'item_id', 'left')
                      .withColumn('model', F.lit(f'{base}_gem{CHOSEN_STRENGTH:g}')))
        target = run_dir / 'models' / 'als_gem'
        target.mkdir(parents=True, exist_ok=True)
        candidates.write.mode('overwrite').parquet(str(target / 'bundle_candidates'))
        (target / 'params.json').write_text(json.dumps(dict(fm.params, gem_strength=CHOSEN_STRENGTH,
                                                            gem_k=K_FADE), indent=2))
        (spark.read.parquet(str(target / 'bundle_candidates')).groupBy('popularity_band')
         .agg(F.count('*').alias('candidates'), F.sum(F.col('can_anchor').cast('long')).alias('anchors'),
              F.sum(F.col('can_bundle').cast('long')).alias('bundleable'))
         .orderBy('popularity_band').show())

# %%
if __name__ == "__main__":
    spark.stop()
