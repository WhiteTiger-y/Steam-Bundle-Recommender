# %% [markdown]
# # Why these games go together: FP-Growth co-play rules for `bundle_reason`
#
# `07_bundles` picks each bundle's games. This notebook explains the bundles
# with one line each, taken from what players actually play together. For
# example: "Players who play PAYDAY 2 are 3.1x as likely to also play Dead
# Realm (12% of them do)."
#
# 1. **Transactions:** one per player, the priced, bundleable games they have
#    played, from training-visible data only (`features/train_visible_interactions`,
#    so held-out games never leak in). Only each player's `TOP_K` most-played
#    games are used: collectors with hundreds of games make FP-Growth explode
#    and say little about taste.
# 2. **FP-Growth** (Spark MLlib), minimum support `MIN_SUPPORT`. Only rules
#    with one game on each side, lift >= `MIN_LIFT` and confidence >=
#    `MIN_CONFIDENCE` are kept.
# 3. **Per bundle:** the strongest rule whose two games are both in the
#    bundle. Rules that involve a lesser-known game come first, then the
#    highest lift, then the highest confidence. Bundles with no rule keep
#    `bundle_reason` empty.
#
# `models/bundle_rules.py` has the rules and settings.
#
# Output (inside the run folder):
# - `<run>/models/bundle_rules/`: the rules (Parquet);
# - `bundle_reason` filled in `<run>/models/bundles/`;
# - a `bundle_reason` section added to `<run>/models/bundles_summary.json`.
#
# Run after `07_bundles`. Mining takes about 4 minutes on the full run with
# `"driver_memory": "4g"` in `config/local.json`.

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

from cleaning.common import find_run, load_config, start_spark
from models import bundle_rules

# %% [markdown]
# ## 1. Load the run and the bundles

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    models_dir = run_dir / 'models'
    if not (models_dir / 'bundles').exists():
        raise FileNotFoundError('No models/bundles in this run; run models/07_bundles first')
    rows = pd.read_parquet(models_dir / 'bundles')
    games = pd.read_parquet(run_dir / 'features/game_popularity', columns=['item_id', 'name', 'popularity_band'])
    names = games.set_index('item_id')['name'].to_dict()
    bands = games.set_index('item_id')['popularity_band']
    print('Run:', run_id, '|', f'{len(rows):,} bundle rows')
    spark = start_spark(config, 'SteamBundleRules')

# %% [markdown]
# ## 2. Transactions and FP-Growth

# %%
if __name__ == "__main__":
    started = time.time()
    baskets = bundle_rules.transactions(
        spark.read.parquet(str(run_dir / 'features/train_visible_interactions')),
        spark.read.parquet(str(run_dir / 'features/game_popularity'))).cache()
    n_baskets = baskets.count()
    print(f'{n_baskets:,} transactions; min support {bundle_rules.MIN_SUPPORT} '
          f'= {bundle_rules.MIN_SUPPORT * n_baskets:.0f} players')
    rules = bundle_rules.mine_rules(baskets).toPandas()
    baskets.unpersist()
    print(f'{len(rules):,} single-game rules with lift >= {bundle_rules.MIN_LIFT} and confidence >= '
          f'{bundle_rules.MIN_CONFIDENCE} | {time.time() - started:.0f}s')

# %% [markdown]
# ## 3. Pick a rule for each bundle

# %%
if __name__ == "__main__":
    chosen = bundle_rules.bundle_rules(rows, rules, bands)
    out = bundle_rules.add_bundle_reasons(rows, chosen, names)
    if len(out) != len(rows) or list(out.columns) != list(rows.columns):
        raise AssertionError('Adding reasons changed the bundle rows')
    reason_info = bundle_rules.reason_summary(rows, chosen)
    print(json.dumps(reason_info, indent=2))

# %% [markdown]
# ## 4. Save

# %%
if __name__ == "__main__":
    target = models_dir / 'bundle_rules'
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob('*.parquet'):
        old.unlink()
    rules.to_parquet(target / 'part-0.parquet', index=False)
    for old in (models_dir / 'bundles').glob('*.parquet'):
        old.unlink()
    out.to_parquet(models_dir / 'bundles' / 'part-0.parquet', index=False)
    summary_path = models_dir / 'bundles_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    summary['bundle_reason'] = {
        'settings': {'top_k': bundle_rules.TOP_K, 'min_support': bundle_rules.MIN_SUPPORT,
                     'min_lift': bundle_rules.MIN_LIFT,
                     'min_confidence': bundle_rules.MIN_CONFIDENCE, 'source': 'features/train_visible_interactions (played)'},
        'transactions': n_baskets,
        'rules': len(rules),
        'models': reason_info,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Saved {len(rules):,} rules -> {target}; bundle_reason filled in {models_dir / "bundles"}')

# %% [markdown]
# ## 5. Look at some rules and bundles

# %%
if __name__ == "__main__":
    view = rules.assign(antecedent=rules['antecedent_item_id'].map(names),
                        consequent=rules['consequent_item_id'].map(names),
                        consequent_band=rules['consequent_item_id'].map(bands))
    print('Strongest rules that lead to a lesser-known game:')
    print(view[view['consequent_band'].isin(bundle_rules.GEM_BANDS)]
          .nlargest(10, 'lift')[['antecedent', 'consequent', 'consequent_band', 'confidence', 'lift']]
          .round(3).to_string(index=False))
    sample = out.dropna(subset=['bundle_reason']).drop_duplicates(bundle_rules.BUNDLE_KEY)
    for _, b in sample.groupby('model').sample(2, random_state=1).iterrows():
        games_in = out[(out['user_id'] == b['user_id']) & (out['model'] == b['model'])
                       & (out['bundle_rank'] == b['bundle_rank'])]['item_id'].map(names)
        print(f"\n{b['model']}: {', '.join(games_in)}\n  {b['bundle_reason']}")
