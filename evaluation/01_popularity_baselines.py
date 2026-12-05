# %% [markdown]
# # Popularity baselines
#
# The first two recommenders scored by the evaluation harness
# (`evaluation/harness.py`). Every later model must beat them on the same split.
#
# - **Global popularity**: the recommendable games most played in training,
#   skipping what the player already owns in training.
# - **Genre popularity**: the most-played games of the player's main genre
#   (largest training exposure), topped up with global popularity. Players
#   without a genre profile get global popularity.
#
# Results are reported on five answer sets (all hidden games, recommendable
# hidden games, hidden games with a known price, strong hidden games, hidden
# games outside the popular band), overall and by evaluation group, with
# coverage, the share of each popularity band and novelty. **Tune on validation; the test split
# is used once, for the final table** (set `eval_split` in the config).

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

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    split, ks = config['eval_split'], config['eval_k']
    print('Run:', run_id, '| split:', split, '| K:', ks)
    spark = start_spark(config, 'SteamPopularityBaselines')
    tables = harness.load_run(spark, run_dir)
    popularity = harness.item_popularity(tables['train'], tables['groups']).cache()
    users = tables['targets'].filter(F.col('split') == split).select('user_id').distinct().cache()
    print(f'Players: {users.count():,} | recommendable games: {popularity.count():,}')

# %% [markdown]
# ## 1. Build the top-K lists and score them

# %%
if __name__ == "__main__":
    max_k = max(ks)
    builders = {
        'global_popularity': lambda: harness.global_popularity(users, popularity, tables['train'], max_k),
        'genre_popularity': lambda: harness.genre_popularity(users, popularity, tables['genre_scores'],
                                                             tables['train'], max_k),
    }
    results = []
    for model, build in builders.items():
        recs = build().cache()
        result = harness.evaluate(recs, tables, popularity, split, ks, config['popularity_band_edges'], model)
        print(model, '->', harness.save_result(run_dir, result))
        results.append(result)
        recs.unpersist()
    if not all(harness.reportable(r) for r in results):
        print('WARNING: this split was built before twin app IDs were merged; do not report these numbers.')

# %% [markdown]
# ## 2. Compare
#
# Hit rate and NDCG at the middle K, for every answer set and player group.
# The recommendable answer set's share of all answers is the ceiling for any
# model that only recommends recommendable games.

# %%
if __name__ == "__main__":
    k = sorted(ks)[len(ks) // 2]
    table = harness.metrics_table(results, k)
    pd.set_option('display.width', 160)
    print(table.pivot_table(index=['answer_set', 'players'], columns='model',
                            values=[f'hit@{k}', f'ndcg@{k}']).round(4).to_string())
    print(json.dumps({r['model']: r['beyond_accuracy'] for r in results}, indent=2))
    spark.stop()
