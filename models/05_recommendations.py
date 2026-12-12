# %% [markdown]
# # Recommendations for the app: every player, every chosen model
#
# Writes the lists the web app shows, for **every player** in `features/user_tiers`
# (cold, unplayed and empty libraries included), so whichever demo players the
# app export picks have a list. Five models, the ones on the results board:
#
# | Model (as in `evaluation/` and the app's `metrics`) | What it is |
# |---|---|
# | `global_popularity` | most-played games |
# | `genre_popularity` | most-played games of the player's main genre |
# | ALS (`models/als/params.json`) | tuned ALS |
# | ALS + gem boost (`..._gem<strength>`) | ALS with the lift for lesser-known games |
# | blend (`blend_als_pop_K<K>`) | ALS + gem boost mixed with popularity by history size |
#
# Unlike evaluation, the lists skip **every** game the player owns (the whole
# library, hidden games included), because the app shows the real library.
# Players ALS has no taste vector for (nothing liked in training) get no ALS
# list; the blend then falls back to popularity.
#
# Each pick gets a `reason_type` (see `models/reasons.py`) and, for ALS picks, a
# `because_item_id`: the liked game whose ALS vector is closest to the pick.
#
# Output (inside the run folder, raw user IDs, never committed):
# `<run>/models/recommendations/` (Parquet) and `<run>/models/chosen_models.json`.
# The app export (`python -m app.export`) anonymizes the IDs and writes the
# app tables.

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
from models import als, reasons

# %% [markdown]
# ## 1. Load the run, the chosen models and every player

# %%
if __name__ == "__main__":
    TOP_K = 20     # games per list the app gets
    DEPTH = 200    # list depth the blend mixes (as in models/04_blend)
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    spark = start_spark(config, 'SteamRecommendations')
    tables = harness.load_run(spark, run_dir)
    popularity = harness.item_popularity(tables['train'], tables['groups']).cache()
    lesser_below = config['popularity_band_edges'][1]
    players = tables['tiers'].select('user_id').distinct().cache()
    owned_all = spark.read.parquet(str(run_dir / 'features/game_interactions_full')).select('user_id', 'item_id')
    history = tables['tiers'].select('user_id', F.col('train_played_games').alias('n'))

    fm = als.load_model(spark, run_dir / 'models' / 'als')
    read_json = lambda path: json.loads(path.read_text(encoding='utf-8'))
    gem = read_json(run_dir / 'models' / 'als_gem' / 'params.json')
    blend = read_json(run_dir / 'models' / 'blend' / 'params.json')
    GEM_STRENGTH, K_WEIGHT = gem['gem_strength'], blend['k_weight']
    boost = als.gem_boost(popularity, GEM_STRENGTH)
    names = {
        'popularity': 'global_popularity',
        'genre': 'genre_popularity',
        'als': als.model_name(fm.params),
        'als_gem': f'{als.model_name(fm.params)}_gem{GEM_STRENGTH:g}',
        'blend': f'blend_als_pop_K{K_WEIGHT:g}',
    }
    print('Run:', run_id, '| players:', f'{players.count():,}', '| models:', list(names.values()))

# %% [markdown]
# ## 2. Build the five lists
#
# About 5-10 minutes on the full run.

# %%
if __name__ == "__main__":
    started = time.time()
    work = run_dir / 'models' / '_work'
    pop_deep = harness.global_popularity(players, popularity, owned_all, DEPTH).cache()
    genre = harness.genre_popularity(players, popularity, tables['genre_scores'], owned_all, TOP_K)
    als_plain = als.recommend(fm, players, popularity, owned_all, TOP_K, work_dir=work / 'app_als')
    als_deep = als.recommend(fm, players, popularity, owned_all, DEPTH, item_boost=boost,
                             work_dir=work / 'app_als_gem').cache()
    blended = als.blend_lists(als_deep, pop_deep, history, K_WEIGHT, TOP_K, DEPTH, keep_parts=True)

    lists = {
        'popularity': als.to_pandas(pop_deep.filter(F.col('rank') <= TOP_K)),
        'genre': als.to_pandas(genre),
        'als': als.to_pandas(als_plain),
        'als_gem': als.to_pandas(als_deep.filter(F.col('rank') <= TOP_K)),
        'blend': als.to_pandas(blended),
    }
    for key, frame in lists.items():
        print(f'{names[key]:40} {frame["user_id"].nunique():>7,} players {len(frame):>11,} rows')
    print(f'{time.time() - started:.0f}s')

# %% [markdown]
# ## 3. Reasons
#
# - popularity: `popular`
# - genre popularity: `genre_match` when the game has the player's main genre, else `popular`
# - ALS, ALS + gem: `hidden_gem` below the popular band, else `similar_players`
# - blend: whichever part is bigger; the ALS part gives the ALS reason
#
# `because_item_id` for every `similar_players` / `hidden_gem` pick.

# %%
if __name__ == "__main__":
    started = time.time()
    pop_pdf = als.to_pandas(popularity.select('item_id', 'train_players', 'genres_clean'))
    train_players = pop_pdf.set_index('item_id')['train_players']
    genres_of = pop_pdf.set_index('item_id')['genres_clean']
    main_genre = als.to_pandas(harness.main_genres(tables['genre_scores'])).set_index('user_id')['main_genre']

    frames = []
    for key, frame in lists.items():
        frame = frame.copy()
        if key == 'popularity':
            frame['reason_type'], frame['score'] = 'popular', np.nan
        elif key == 'genre':
            frame['reason_type'] = reasons.genre_reasons(frame['item_id'].map(genres_of),
                                                         frame['user_id'].map(main_genre))
            frame['score'] = np.nan
        elif key == 'blend':
            frame['reason_type'] = reasons.blend_reasons(frame['item_id'], frame['als_part'], frame['pop_part'],
                                                         train_players, lesser_below)
        else:
            frame['reason_type'] = reasons.als_reasons(frame['item_id'], train_players, lesser_below)
        frame['model'] = names[key]
        frames.append(frame[['user_id', 'model', 'rank', 'item_id', 'score', 'reason_type']])
    recs = pd.concat(frames, ignore_index=True)

    liked = als.to_pandas(als.als_ratings(spark.read.parquet(str(run_dir / 'features/preference_signals')),
                                          fm.params.get('option', 'preference_weight'))
                          .filter(F.col('rating') > 0).select('user_id', 'item_id'))
    needs = recs['reason_type'].isin(['similar_players', 'hidden_gem'])
    recs['because_item_id'] = None
    recs.loc[needs, 'because_item_id'] = reasons.because_items(
        fm.item_ids, fm.item_vecs, recs.loc[needs, ['user_id', 'item_id']], liked)
    recs = recs.astype({'rank': 'int64', 'score': 'float64'})
    print(recs.groupby(['model', 'reason_type']).size().unstack(fill_value=0).to_string())
    print(f'"Because you played" filled for {recs["because_item_id"].notna().sum() / max(needs.sum(), 1):.1%} '
          f'of ALS picks | {time.time() - started:.0f}s')

# %% [markdown]
# ## 4. Check and save
#
# Fails instead of saving if a list repeats a game, has rank gaps, shows a game
# that cannot be recommended, or shows a game the player owns.

# %%
if __name__ == "__main__":
    owned_pdf = als.to_pandas(owned_all)
    recommendable = set(pop_pdf['item_id'])
    problems = reasons.check_lists(recs, owned_pdf, recommendable, TOP_K)
    if problems:
        raise AssertionError('Recommendations not saved:\n  ' + '\n  '.join(problems))
    out = run_dir / 'models' / 'recommendations'
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.parquet'):
        old.unlink()
    recs.to_parquet(out / 'part-0.parquet', index=False)
    chosen = {
        'run_id': run_id, 'top_k': TOP_K,
        'models': [
            {'model': names['popularity'], 'label': 'Popular', 'params': {}},
            {'model': names['genre'], 'label': 'Popular in your genre', 'params': {}},
            {'model': names['als'], 'label': 'ALS', 'params': fm.params},
            {'model': names['als_gem'], 'label': 'ALS + gem boost',
             'params': dict(fm.params, gem_strength=GEM_STRENGTH)},
            {'model': names['blend'], 'label': 'Blend (final)', 'params': blend, 'default': True},
        ],
    }
    (run_dir / 'models' / 'chosen_models.json').write_text(json.dumps(chosen, indent=2), encoding='utf-8')
    print(f'Saved {len(recs):,} rows for {recs["user_id"].nunique():,} players -> {out}')

# %% [markdown]
# ## 5. Look at one player

# %%
if __name__ == "__main__":
    names_of = als.to_pandas(tables['groups'].select('item_id', 'name')).set_index('item_id')['name']
    someone = recs.loc[recs['model'] == names['blend'], 'user_id'].sample(1, random_state=3).iat[0]
    view = recs[(recs['user_id'] == someone) & (recs['model'] == names['blend'])].head(10).copy()
    view['game'] = view['item_id'].map(names_of)
    view['because'] = view['because_item_id'].map(names_of)
    print(view[['rank', 'game', 'reason_type', 'because']].to_string(index=False))

# %%
if __name__ == "__main__":
    spark.stop()
