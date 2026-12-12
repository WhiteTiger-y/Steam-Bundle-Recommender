# %% [markdown]
# # Beyond accuracy: diversity, exposure, bundles and a revenue scenario
#
# Covers the parts of the proposal that hit rate does not:
#
# - **Objective 6, diversity:** how varied each top-20 list is (genre distance
#   between its games, number of genres).
# - **Objective 7, commercial interpretation:** which games and developers get
#   shown (exposure), an engagement proxy, and a clearly labelled revenue
#   **scenario** for the bundles.
# - **Objective 5, bundle quality:** genres per bundle and the share of bundles
#   with a co-play (FP-Growth) reason, measured even though they do not drive the
#   bundle ranking.
#
# Reads only saved lists (`models/recommendations`, `models/bundles`): no
# hidden game is used, so this does not touch the final test.
#
# Writes `<run>/models/beyond_accuracy/`: `lists.csv`, `bundles.csv`,
# `revenue_scenario.csv`, `summary.json`, `beyond_accuracy.png`.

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
from pyspark.sql import functions as F

from cleaning.common import find_run, load_config, start_spark
from evaluation import harness
from models import als, insights

# %% [markdown]
# ## 1. Load the lists and game facts

# %%
if __name__ == "__main__":
    TAKE_RATES = [0.01, 0.05, 0.10]   # scenario: share of players who buy their top bundle
    started = time.time()
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    edges = config['popularity_band_edges']
    spark = start_spark(config, 'SteamBeyondAccuracy')
    tables = harness.load_run(spark, run_dir)
    popularity = harness.item_popularity(tables['train'], tables['groups'])
    engagement = (tables['train'].filter(F.col('playtime_min') > 0).groupBy('item_id')
                  .agg((F.expr('percentile_approx(playtime_min, 0.5)') / 60.0).alias('median_hours')))
    games = als.to_pandas(
        tables['groups'].select('item_id', 'name', 'genres_clean', 'developer', 'publisher', 'list_price')
        .join(popularity.select('item_id', 'train_players'), 'item_id', 'left')
        .join(engagement, 'item_id', 'left')).set_index('item_id')
    games['train_players'] = games['train_players'].fillna(0)
    games['band'] = insights.band_of(games['train_players'], edges)
    recommendable = int(popularity.count())

    chosen = json.loads((run_dir / 'models' / 'chosen_models.json').read_text(encoding='utf-8'))
    labels = {m['model']: m['label'] for m in chosen['models']}
    recs = pd.read_parquet(run_dir / 'models' / 'recommendations', columns=['user_id', 'model', 'rank', 'item_id'])
    recs = recs[recs['model'].isin(labels)]
    print(f'Run {run_id} | {len(recs):,} list rows | {recommendable:,} recommendable games | '
          f'{time.time() - started:.0f}s')

# %% [markdown]
# ## 2. Top-20 lists: diversity, exposure, engagement proxy
#
# - **ILD** (intra-list diversity): average genre distance between two games in a
#   list, 0 = same genres, 1 = no shared genre.
# - **Catalog used**: share of recommendable games shown to at least one player.
# - **Gini**: how unequal exposure is across shown games (near 1 = a few games
#   take almost every slot).
# - **Median hours**: how long players who played a recommended game typically
#   played it (an engagement proxy, not a prediction for this player).

# %%
if __name__ == "__main__":
    rows = []
    for model, part in recs.groupby('model'):
        div = insights.list_diversity(part, games['genres_clean'], ['user_id'])
        shown = part['item_id'].value_counts()
        info = games.reindex(part['item_id'])
        rows.append({
            'model': labels[model],
            'players': part['user_id'].nunique(),
            'ild': div['ild'].mean(),
            'genres_per_list': div['distinct_genres'].mean(),
            'popular_slots': (info['band'] == 'popular').mean(),
            'mid_slots': (info['band'] == 'mid').mean(),
            'niche_slots': (info['band'] == 'niche').mean(),
            'distinct_games': len(shown),
            'catalog_used': len(shown) / recommendable,
            'top10_games_share': shown.head(10).sum() / shown.sum(),
            'gini': insights.gini(shown.to_numpy()),
            'distinct_developers': games.reindex(shown.index)['developer'].nunique(),
            'distinct_publishers': games.reindex(shown.index)['publisher'].nunique(),
            'median_hours': info['median_hours'].mean(),
        })
    order = [m['label'] for m in chosen['models']]
    lists = pd.DataFrame(rows).set_index('model').loc[[o for o in order if o in {r['model'] for r in rows}]]
    out = run_dir / 'models' / 'beyond_accuracy'
    out.mkdir(parents=True, exist_ok=True)
    lists.to_csv(out / 'lists.csv')
    pd.set_option('display.width', 220)
    print(lists.round(3).to_string())

# %% [markdown]
# ## 3. Bundles: size, genre mix, co-play reasons, lesser-known share
#
# Needs `models/07_bundles` (and `08_bundle_rules` for reasons). Skipped if they
# have not been run on this run folder.

# %%
if __name__ == "__main__":
    bundles_dir = run_dir / 'models' / 'bundles'
    bundles = pd.read_parquet(bundles_dir) if bundles_dir.exists() else None
    if bundles is None or not len(bundles):
        print('No bundles in this run yet: run models/07_bundles and 08_bundle_rules first.')
        bundle_table, revenue = pd.DataFrame(), pd.DataFrame()
    else:
        bundle_table = insights.bundle_stats(bundles, games['genres_clean'], games['band'])
        bundle_table.index = bundle_table.index.map(lambda m: labels.get(m, m))
        bundle_table.to_csv(out / 'bundles.csv')
        print(bundle_table.round(3).to_string())

# %% [markdown]
# ## 4. Revenue scenario (not a forecast)
#
# **If** a share of players bought their top-ranked bundle at the simulated
# bundle price, how much would be spent and how much of it would go to
# lesser-known (mid and niche) games? Price per game inside a bundle is its list
# price after the bundle discount. Real purchases, discounts and uptake would need
# an experiment; the take rates are assumptions.

# %%
if __name__ == "__main__":
    if bundles is not None and len(bundles):
        revenue = insights.revenue_scenario(bundles, games['band'], TAKE_RATES)
        revenue['model'] = revenue['model'].map(lambda m: labels.get(m, m))
        revenue.to_csv(out / 'revenue_scenario.csv', index=False)
        print(revenue.round(2).to_string(index=False))

# %%
if __name__ == "__main__":
    summary = {'run_id': run_id, 'band_edges': edges, 'take_rates': TAKE_RATES,
               'lists': lists.reset_index().to_dict(orient='records'),
               'bundles': bundle_table.reset_index().to_dict(orient='records'),
               'revenue_scenario': revenue.to_dict(orient='records')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')

    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    left.bar(lists.index, lists['ild'])
    left.set_ylabel('Genre diversity in a top-20 list (ILD)')
    left.set_title('Diversity')
    left.tick_params(axis='x', rotation=20)
    shares = lists[['popular_slots', 'mid_slots', 'niche_slots']]
    bottom = np.zeros(len(shares))
    for col, label in zip(shares.columns, ['popular', 'mid', 'niche']):
        right.bar(shares.index, shares[col], bottom=bottom, label=label)
        bottom += shares[col].to_numpy()
    right.set_ylabel('Share of recommendation slots')
    right.set_title('Exposure by game popularity')
    right.legend(frameon=False)
    right.tick_params(axis='x', rotation=20)
    fig.tight_layout()
    fig.savefig(out / 'beyond_accuracy.png', dpi=150)
    print('Saved:', out, f'| {time.time() - started:.0f}s')
    plt.show()

# %%
if __name__ == "__main__":
    spark.stop()
