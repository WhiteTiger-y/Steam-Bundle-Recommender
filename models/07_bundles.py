# %% [markdown]
# # Bundles for the app: one well-known game plus lesser-known picks, inside a budget
#
# The project's goal: suggest 3-5 game bundles a player would buy, built
# around one game they are likely to want and filled with lesser-known games
# they probably have not found yet, at a price that fits what they usually pay.
#
# Two sets of bundles (`models/bundles.py` has the rules):
#
# | Model (as in `chosen_models.json`) | Players | Candidates |
# |---|---|---|
# | ALS + gem boost (`..._gem<strength>`) | everyone with an ALS list | `models/als_gem/bundle_candidates` (top 200), else the gem model's top 20 in `models/recommendations/` |
# | `global_popularity` | every player, cold and empty libraries included | the most-played priced games of each popularity band |
#
# - **Anchor:** the best-ranked `can_anchor` game (popular band, priced).
# - **Lesser-known picks:** `mid` / `niche` games that still fit, ranked by three
#   things: the model's rank (engagement), a co-play rule with the anchor
#   (moves a game up `RULE_BONUS` places) and a genre not yet in the bundle
#   (moves it up `GENRE_BONUS` places).
# - **Budget:** 25th-75th percentile of the list prices of the paid games the
#   player owns, x 4 games; players with fewer than 3 paid games get the band
#   over all players. If nothing fits, the band is widened up to 2x and the
#   bundle is flagged `budget_widened`.
# - **Price:** list total less the median discount of real game-only bundles
#   of 3-5 games in `bundle_data`.
# - **Reasons:** `reason_type` and `because_item_id` per game, the same values
#   as `models/reasons.py`.
#
# Output (inside the run folder, raw user IDs, never committed):
# `<run>/models/bundles/` (Parquet, one row per bundle game) and
# `<run>/models/bundles_summary.json` (rules, discount, headline numbers). The
# app export reads the Parquet folder.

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

from cleaning.common import find_run, load_config, source_path, source_records
from models import als, bundle_rules, bundles, reasons

# %% [markdown]
# ## 1. Load the run

# %%
if __name__ == "__main__":
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    models_dir = run_dir / 'models'
    read = lambda path, **kw: pd.read_parquet(run_dir / path, **kw)
    lesser_below = config['popularity_band_edges'][1]

    players = read('features/user_tiers', columns=['user_id'])['user_id'].drop_duplicates()
    owned = read('features/game_interactions_full', columns=['user_id', 'item_id']).drop_duplicates()
    games = read('features/game_popularity', columns=['item_id', 'name', 'train_players', 'train_owners',
                                                      'popularity_band', 'can_bundle', 'can_anchor', 'list_price'])
    gem_params = json.loads((models_dir / 'als_gem' / 'params.json').read_text(encoding='utf-8'))
    GEM_MODEL = f"{als.model_name(gem_params)}_gem{gem_params['gem_strength']:g}"
    POP_MODEL = 'global_popularity'
    chosen = json.loads((models_dir / 'chosen_models.json').read_text(encoding='utf-8'))
    offered = [m['model'] for m in chosen['models']]
    missing = [m for m in (GEM_MODEL, POP_MODEL) if m not in offered]
    if missing:
        raise ValueError(f'Not in chosen_models.json: {missing}; run models/05_recommendations first')
    print('Run:', run_id, '| players:', f'{len(players):,}', '| models:', GEM_MODEL, POP_MODEL)

# %% [markdown]
# ## 2. Discount from real bundles
#
# Only bundles whose every item is a game (no DLC, soundtracks or videos) and
# that hold 3-5 items, the sizes we build.

# %%
if __name__ == "__main__":
    roles = read('games/item_catalog', columns=['item_id', 'role']).set_index('item_id')['role'].to_dict()
    stats = {}
    records = (row for _, row in source_records(source_path(config['raw_dir'], 'bundle_data.json'), config,
                                                lambda *args: None, stats))
    discount_info = bundles.real_bundle_discounts(records, roles)
    DISCOUNT = discount_info['discount']
    print(f"Discount {DISCOUNT:.1%} = median of {discount_info['bundles_used']} game-only bundles "
          f"(of {discount_info['bundles_read']} read); by size: {discount_info['by_size']}")

# %% [markdown]
# ## 3. Budget bands

# %%
if __name__ == "__main__":
    owned_prices = owned.merge(games[['item_id', 'list_price']], on='item_id', how='left')
    budgets = bundles.budget_bands(players, owned_prices)
    print(budgets['budget_source'].value_counts().to_string())
    print(budgets[['budget_low', 'budget_high']].describe().round(1).to_string())

# %% [markdown]
# ## 4. Co-play rules and genres
#
# The FP-Growth rules of this run (`models/bundle_rules/`). They are read when
# they are already there and mined once when they are not (about 4 minutes, with
# `"driver_memory": "4g"` in `config/local.json`). They come from training-visible
# data only.

# %%
if __name__ == "__main__":
    rules, _ = bundle_rules.load_or_mine(run_dir, config)
    genres = read('games/game_groups', columns=['game_group_id', 'genres_clean']).set_index('game_group_id')['genres_clean']
    compat = bundles.Compatibility(genres, rules, config['non_taste_genres'])

# %% [markdown]
# ## 5. Build the bundles
#
# A few minutes on the full run.

# %%
if __name__ == "__main__":
    started = time.time()
    cand_cols = ['user_id', 'rank', 'item_id', 'list_price', 'can_anchor', 'popularity_band']
    deep = read('models/als_gem/bundle_candidates', columns=cand_cols)
    recs = read('models/recommendations', columns=['user_id', 'model', 'rank', 'item_id'])
    top = recs[(recs['model'] == GEM_MODEL) & ~recs['user_id'].isin(set(deep['user_id']))]
    top = top.drop(columns='model').merge(games[['item_id', 'list_price', 'can_anchor', 'popularity_band']],
                                          on='item_id', how='inner')
    gem_candidates = pd.concat([deep, top[cand_cols]], ignore_index=True)
    gem_candidates = gem_candidates[gem_candidates['item_id'].isin(set(games.loc[games['can_bundle'], 'item_id']))]
    print(f"{GEM_MODEL}: {deep['user_id'].nunique():,} players with 200 candidates, "
          f"{top['user_id'].nunique():,} more with the top 20")
    rows = bundles.bundles_from_lists(gem_candidates, budgets, GEM_MODEL, DISCOUNT, compat)
    rows += bundles.bundles_from_shared_list(bundles.shared_candidates(games), players, owned, budgets,
                                             POP_MODEL, DISCOUNT, compat)
    out = pd.DataFrame(rows)
    print(f'{len(out):,} rows | {time.time() - started:.0f}s')

# %% [markdown]
# ## 6. Reasons
#
# - gem model: `hidden_gem` below the popular band, else `similar_players`
#   (as on the Recommendations page), with the liked game closest in ALS as
#   `because_item_id`;
# - popularity: `popular`.
#
# `bundle_reason` (one line per bundle from an FP-Growth co-play rule) is left
# empty here and filled by `08_bundle_rules`.

# %%
if __name__ == "__main__":
    started = time.time()
    train_players = games.set_index('item_id')['train_players']
    is_gem = out['model'] == GEM_MODEL
    out['reason_type'] = 'popular'
    out.loc[is_gem, 'reason_type'] = reasons.als_reasons(out.loc[is_gem, 'item_id'], train_players, lesser_below)
    fm = als.load_model(None, models_dir / 'als')
    prefs = read('features/preference_signals', columns=['user_id', 'item_id', 'preference_weight', 'playtime_min'])
    liked = (prefs[prefs['preference_weight'] > 0] if fm.params.get('option', 'preference_weight') == 'preference_weight'
             else prefs[prefs['playtime_min'] > 0])[['user_id', 'item_id']]
    out['because_item_id'] = None
    out.loc[is_gem, 'because_item_id'] = reasons.because_items(fm.item_ids, fm.item_vecs,
                                                               out.loc[is_gem, ['user_id', 'item_id']], liked)
    out['bundle_reason'] = None
    out = out[bundles.OUTPUT_COLUMNS].astype({'bundle_rank': 'int64', 'position': 'int64',
                                              'budget_widened': 'bool', 'because_item_id': 'object',
                                              'bundle_reason': 'string'})
    print(out.groupby(['model', 'reason_type']).size().unstack(fill_value=0).to_string())
    print(f'{time.time() - started:.0f}s')

# %% [markdown]
# ## 7. Check and save
#
# Fails instead of saving if a bundle has the wrong size, repeats a game, holds
# a game that cannot be bundled or that the player owns, or if its prices do
# not add up.

# %%
if __name__ == "__main__":
    problems = bundles.check_bundles(out, owned, games, reasons.REASON_TYPES)
    if problems:
        raise AssertionError('Bundles not saved:\n  ' + '\n  '.join(problems))
    target = models_dir / 'bundles'
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob('*.parquet'):
        old.unlink()
    out.to_parquet(target / 'part-0.parquet', index=False)
    result = {
        'run_id': run_id,
        'models': [GEM_MODEL, POP_MODEL],
        'rules': {'bundle_size': list(bundles.BUNDLE_SIZE), 'target_size': bundles.TARGET_SIZE,
                  'bundles_per_player': bundles.N_BUNDLES, 'gem_bands': list(bundles.GEM_BANDS),
                  'widen_steps': list(bundles.WIDEN_STEPS), 'budget_quantiles': list(bundles.BUDGET_QUANTILES),
                  'min_priced_games': bundles.MIN_PRICED_GAMES, 'rule_bonus': compat.rule_bonus,
                  'genre_bonus': compat.genre_bonus},
        'discount': discount_info,
        'budget_sources': budgets['budget_source'].value_counts().to_dict(),
        'models_summary': bundles.summary(out, games.set_index('item_id')['popularity_band'], len(players)),
    }
    (models_dir / 'bundles_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['models_summary'], indent=2))
    print(f'Saved {len(out):,} rows for {out["user_id"].nunique():,} players -> {target}')

# %% [markdown]
# ## 8. Look at one player

# %%
if __name__ == "__main__":
    names = games.set_index('item_id')['name']
    bands = games.set_index('item_id')['popularity_band']
    someone = out.loc[out['model'] == GEM_MODEL, 'user_id'].sample(1, random_state=3).iat[0]
    view = out[(out['user_id'] == someone) & (out['model'] == GEM_MODEL)].copy()
    view['game'] = view['item_id'].map(names)
    view['band'] = view['item_id'].map(bands)
    view['because'] = view['because_item_id'].map(names)
    print(f"Budget ${view['budget_low'].iat[0]:.0f}-${view['budget_high'].iat[0]:.0f} "
          f"({view['budget_source'].iat[0]})")
    for rank, b in view.groupby('bundle_rank'):
        print(f"\nBundle {rank}: list ${b['list_total'].iat[0]:.2f} -> ${b['bundle_price'].iat[0]:.2f}"
              f"{' (budget widened)' if b['budget_widened'].iat[0] else ''}")
        print(b[['position', 'game', 'band', 'list_price', 'reason_type', 'because']].to_string(index=False))
