"""Write data.js: every number and sprite on the page, read from saved results.

    python docs/presentation/web/build_data.py

Reads the frozen run, data/app_live, data/app_live_2026 and docs/presentation/model_training_2016_vs_2026.md.
Changes none of them. The output holds no player IDs: game data, totals and one made-up library.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]

import numpy as np
import pandas as pd

from app import live_model
from cleaning.common import find_run, load_config
from play import play, sprite

# (game, look-alike) for the sprite scene, 2016 model.
PAIRS = [('Portal 2', 'Portal'), ('Euro Truck Simulator 2', 'American Truck Simulator'),
         ('Football Manager 2016', 'Football Manager 2015')]
# The example on slide 5 of the deck: one real, anonymized player's bundle.
EXAMPLE = ['218680', '249990', '238370', '352460']
# A made-up library for showing the page without a key or internet: name -> hours played.
TEST_PLAYER = {
    'Hades': 62, 'Hollow Knight': 48, 'Stardew Valley': 110, 'Dead Cells': 35, 'Slay the Spire': 71, 'Celeste': 14,
    'Terraria': 55, 'Portal 2': 12, 'Subnautica': 22, 'Among Us': 3, 'Cult of the Lamb': 18, 'Vampire Survivors': 41,
    'Enter the Gungeon': 26, 'Risk of Rain 2': 30, 'Valheim': 44, 'Undertale': 9, 'Inscryption': 16, 'Darkest Dungeon®': 27,
    'RimWorld': 80, 'Factorio': 64, 'Slime Rancher': 11, 'Oxygen Not Included': 37, 'Katana ZERO': 7, 'Cuphead': 0,
    'Return of the Obra Dinn': 0, 'Disco Elysium': 0}


def similar(model, names):
    """Each game's sprite and how close it is to the first game of the list (cosine)."""
    info = model.games.drop_duplicates('name').set_index('name')['item_id']
    position = {g: i for i, g in enumerate(model.item_ids)}
    vectors = [model.item_vecs[position[info[n]]] for n in names]
    unit = [v / np.linalg.norm(v) for v in vectors]
    return vectors, unit


def season_2026():
    """The held-out results table of docs/presentation/model_training_2016_vs_2026.md."""
    text = (ROOT / 'docs' / 'presentation' / 'model_training_2016_vs_2026.md').read_text(encoding='utf-8')
    table = text[text.index('Hit@20 on post-2016 targets'):]
    rows = re.findall(r'^\| (Popularity|ALS|Boosted ALS|Blend) \| ([\d.]+)% \| [\d.]+ \| [\d.]+% \| ([\d.]+)% \|', table, re.M)
    if len(rows) != 4:
        raise ValueError('The 2026 results table has changed: check the pattern.')
    label = {'Popularity': 'Popular', 'Boosted ALS': 'ALS + discovery'}
    return [{'model': label.get(m, m), 'all': float(a), 'recent': float(r)} for m, a, r in rows]


def pipeline_stops(run, load, quality, games):
    """One fact per pipeline step, for the subway line."""
    gem = pd.read_csv(run / 'models/gem_boost/gem_boost.csv').set_index('strength')['mid share']
    chosen = load('models/blend/params.json')
    baseline = load('evaluation/global_popularity__validation.json')['metrics']
    popular = next(m['hit@20'] for m in baseline if m['players'] == 'all players' and m['answer_set'] == 'all')
    lists = pd.read_csv(run / 'models/beyond_accuracy/lists.csv').set_index('model')
    summary = load('models/bundles_summary.json')
    return [
        ['Load', f"{quality['ownership_pairs'] / 1e6:.1f}M", 'owned games read'],
        ['Clean games', f"{games['recommendable_games']:,}", 'games we can recommend'],
        ['Clean players', f"{load('reports/03_user_cleaning.json')['split_counts']['test']:,}", 'players with one game hidden'],
        ['Baselines', f'{100 * popular:.0f}%', 'found by popular picks: the score to beat'],
        ['ALS', str(load('models/als/params.json')['rank']), 'numbers learned for every game and player'],
        ['New-player test', f"{load('models/als_cold_start/results.json')['stand_ins']:,}", 'players hidden from training'],
        ['Discovery boost', f"{gem[chosen['gem_strength']] / gem[0]:.0f}x", 'as many lesser-known picks'],
        ['Blend', str(chosen['k_weight']), 'games played before your taste counts half'],
        ['Top 20 lists', f"{int(lists.loc['Blend (final)', 'players']):,}", 'players get 20 picks'],
        ['Bundles', f"{summary['models_summary']['als_preference_weight_r64_a20_gem4']['bundles']:,}", 'bundles of hidden gems'],
        ['Reasons', f"{summary['bundle_reason']['rules']:,}", 'played-together patterns'],
    ]


def main():
    run_id, run = find_run(load_config(ROOT), after='03_user_cleaning')
    models = run / 'models'
    load = lambda path: json.loads((run / path).read_text(encoding='utf-8'))
    old, new = live_model.load(ROOT / 'data/app_live'), live_model.load(ROOT / 'data/app_live_2026')
    quality = load('reports/01_load_sources.json')['quality']
    games = load('reports/03_user_cleaning.json')['games_step']

    names = [n for pair in PAIRS for n in pair]
    vectors, unit = similar(old, names)
    sprites = [{'name': n, 'sprite': sprite(v), 'match': [round(float(u @ w), 2) for w in unit]}
               for n, v, u in zip(names, vectors, unit)]
    numbers = [round(float(x), 2) for x in vectors[0]]

    ci = pd.read_csv(models / 'final_test/confidence_intervals.csv')
    ci = ci[ci['players'] == 'all players'].sort_values('hit@20', ascending=False)
    lists = pd.read_csv(models / 'beyond_accuracy/lists.csv').set_index('model')['distinct_games']
    summary = load('models/bundles_summary.json')
    gem = 'als_preference_weight_r64_a20_gem4'

    sys.path.insert(0, str(HERE.parent))
    from make_charts import BLEND_HTML, cold_start_table
    cold = cold_start_table(BLEND_HTML.read_text(encoding='utf-8'))

    info = old.games.set_index('item_id')
    position = {g: i for i, g in enumerate(old.item_ids)}
    prices = [float(info.at[i, 'list_price']) for i in EXAMPLE]
    by_name = new.games.drop_duplicates('name').set_index('name')['item_id']
    app_of = new.catalog.drop_duplicates('game_group_id').set_index('game_group_id')['item_id']
    library = [{'item_id': str(app_of[by_name[n]]), 'item_name': n, 'playtime_forever': 60 * h}
               for n, h in TEST_PLAYER.items() if n in by_name]

    show = {
        'run': run_id,
        'players': quality['users'], 'owned': quality['ownership_pairs'], 'unplayed': quality['zero_playtime_pairs'],
        'stops': pipeline_stops(run, load, quality, games),
        'numbers': numbers, 'sprites': sprites,
        'cold': [{'known': int(n), 'als': r['K=0'], 'blend': r['K=10'], 'popular': r['popularity']}
                 for n, r in cold.iterrows()],
        'test': {'players': int(ci['answers'].iloc[0]),
                 'scores': [{'model': r['label'].replace(' (final)', '').replace('gem boost', 'discovery'),
                             'hit': r['hit@20'], 'low': r['low'], 'high': r['high']} for _, r in ci.iterrows()]},
        'catalog': {'games': games['recommendable_games'], 'popular': int(lists['Popular']),
                    'als': int(lists['ALS']), 'blend': int(lists['Blend (final)'])},
        'bundles': {'lesser': summary['models_summary'][gem]['lesser_known_share_of_games'],
                    'in_budget': summary['models_summary'][gem]['fits_own_budget'],
                    'together': summary['bundle_reason']['models'][gem]['share_with_reason'],
                    'real_bundles': summary['discount']['bundles_used']},
        'example': {'list': round(sum(prices), 2), 'price': 48.70, 'budget': [39, 80], 'games': [
            {'id': i, 'name': info.at[i, 'name'], 'price': p, 'famous': info.at[i, 'popularity_band'] == 'popular',
             'sprite': sprite(old.item_vecs[position[i]]) if i in position else None} for i, p in zip(EXAMPLE, prices)]},
        'season': {'accounts': 702, 'recent_targets': 339, 'scores': season_2026(),
                   'recent_games': int((new.games['can_recommend'] & (new.games['release'].dt.year > 2016)).sum())},
        'test_player': {**play(new, 'u000000000000', library)},
    }
    assert round(show['example']['list'] * (1 - old.settings['discount']), 2) == show['example']['price']
    text = json.dumps(show, ensure_ascii=False, separators=(',', ':'), default=lambda v: v.item())
    assert '7656119' not in text
    (HERE / 'data.js').write_text(f'window.SHOW = {text};\n', encoding='utf-8')
    print(f'Run {run_id} | data.js {len(text) / 1024:.0f} KB | test player: {len(show["test_player"]["bundles"])} bundles')


if __name__ == '__main__':
    main()
