"""Collect the Track B charts and write every number the slides use, with its source.

    python docs/presentation/make_charts.py

Reads saved results only (no Spark, no hidden games). Copies the final test and segment
charts from the run, draws the rest from the saved tables, and writes
docs/presentation/track_b_numbers.md. Run models/11_confidence_intervals first.
"""
import html
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from cleaning.common import find_run, load_config

HERE = Path(__file__).resolve().parent
CHARTS = HERE / 'charts'
BLEND_HTML = ROOT / 'models' / '04_blend.html'
# models/als_cold_start/cold_start.png is left out on purpose: it was drawn with alpha 10,
# before alpha 20 was chosen.
SAVED_CHARTS = ['final_test/final_test.png', 'segments/segments.png']


def cold_start_table(text):
    """The cold-start table printed by models/04_blend (its scores were not saved as a file).

    Returns hit@20 by known games, with columns K=0 (ALS alone), K=5, K=10, K=20, popularity.
    """
    text = html.unescape(re.sub(r'<[^>]+>', '', text))
    header = re.search(r'^model\s+(K=0\s.*popularity)\s*\nknown games\s*\n((?:\d+(?:\s+0\.\d+)+\s*\n?)+)', text, re.M)
    if header is None:
        raise ValueError('No cold-start table found in the blend notebook export.')
    rows = [line.split() for line in header.group(2).strip().splitlines()]
    return pd.DataFrame([[float(v) for v in r[1:]] for r in rows], columns=header.group(1).split(),
                        index=pd.Index([int(r[0]) for r in rows], name='known games'))


def blend_table(run_dir):
    """Validation hit@20 by K and player group."""
    rows = {}
    for path in (run_dir / 'evaluation').glob('blend_als_pop_K*__validation.json'):
        k = int(re.search(r'_K(\d+)__', path.name).group(1))
        metrics = json.loads(path.read_text(encoding='utf-8'))['metrics']
        rows[k] = {m['players']: m['hit@20'] for m in metrics if m['answer_set'] == 'all'}
    return pd.DataFrame(rows).T.sort_index()[['3-9', '10-19', '20+', 'all players']]


def finish(fig, ax, name):
    ax.grid(axis='y', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHARTS / name, dpi=150)
    plt.close(fig)


def draw_cold_start(cold):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = range(len(cold))
    for col, label, style in [('K=10', 'Blend (K = 10)', dict(color='#9467bd', marker='o')),
                              ('popularity', 'Popular', dict(color='#7f7f7f', linestyle='--')),
                              ('K=0', 'ALS alone', dict(color='#2ca02c', marker='o'))]:
        ax.plot(x, 100 * cold[col], label=label, linewidth=2, **style)
    for i in x:
        ax.annotate(f"{100 * cold['K=10'].iloc[i]:.1f}", (i, 100 * cold['K=10'].iloc[i]), xytext=(0, 8),
                    textcoords='offset points', ha='center', fontsize=9)
        ax.annotate(f"{100 * cold['K=0'].iloc[i]:.1f}", (i, 100 * cold['K=0'].iloc[i]), xytext=(0, -15),
                    textcoords='offset points', ha='center', fontsize=9)
    ax.set_xticks(list(x), [str(i) for i in cold.index])
    ax.set_ylim(0, 32)
    ax.set_xlabel('Games we know about the player')
    ax.set_ylabel('Hit rate @20 (%)')
    ax.set_title('New players: the blend covers for ALS (validation)')
    ax.legend(frameon=False, loc='lower right')
    finish(fig, ax, 'cold_start_blend.png')


def draw_blend(blend, chosen_k):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = range(len(blend))
    for col, color in zip(blend.columns, ['#ff7f0e', '#2ca02c', '#1f77b4', '#333333']):
        ax.plot(x, 100 * blend[col], marker='o', color=color, linewidth=3 if col == 'all players' else 1.6,
                label=col if col == 'all players' else f'{col} games')
    ax.axvline(list(blend.index).index(chosen_k), color='#9467bd', linestyle=':', label=f'chosen K = {chosen_k}')
    ax.set_xticks(list(x), [str(k) for k in blend.index])
    ax.set_xlabel('K (higher = more weight on popularity)')
    ax.set_ylabel('Hit rate @20 (%), axis starts at 30')
    ax.set_title('Choosing the blend weight (validation)')
    ax.set_ylim(30, 46)
    ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1, 0.5), fontsize=9)
    finish(fig, ax, 'blend_k.png')


def draw_gem_boost(gem, popular):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    lesser = 100 * (gem['mid share'] + gem['niche share'])
    hits = 100 * gem['hit@20']
    ax.plot(lesser, hits, marker='o', color='#1f77b4', linewidth=2)
    ax.axhline(100 * popular, color='#7f7f7f', linestyle='--')
    ax.annotate('Popular', (62, 100 * popular), xytext=(0, 5), textcoords='offset points', ha='right', color='#555555')
    for strength, x, y in zip(gem['strength'], lesser, hits):
        ax.annotate(f'strength {strength:g}' + (' (chosen)' if strength == 4 else ''), (x, y), xytext=(8, 6),
                    textcoords='offset points', fontsize=9, fontweight='bold' if strength == 4 else 'normal')
    ax.set_xlim(0, 70)
    ax.set_ylim(20, 41)
    ax.set_xlabel('Lesser-known games in the top 20 (%)')
    ax.set_ylabel('Hit rate @20 (%), axis starts at 20')
    ax.set_title('Gem boost: accuracy traded for discovery (validation)')
    finish(fig, ax, 'gem_boost.png')


def draw_reach(lists):
    """Share of slots by popularity band, and different games shown, per model."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    lists = lists.iloc[::-1]
    start = pd.Series(0.0, index=lists.index)
    for col, label, color in [('popular_slots', 'popular', '#9ecae1'), ('mid_slots', 'mid', '#ff7f0e'),
                              ('niche_slots', 'niche', '#d62728')]:
        left.barh(lists['model'], 100 * lists[col], left=100 * start, color=color, label=label)
        start += lists[col]
    left.set_xlabel('Share of top-20 places (%)')
    left.set_title('Which games get the places', pad=26)
    left.legend(frameon=False, ncols=3, loc='lower center', bbox_to_anchor=(0.5, 0.99), fontsize=9)
    bars = right.barh(lists['model'], lists['distinct_games'], color='#1f77b4')
    right.bar_label(bars, labels=[f'{v:,}' for v in lists['distinct_games']], padding=4)
    right.set_xlim(0, 3200)
    right.set_xlabel('Games')
    right.set_title('Different games shown to at least one player', pad=26)
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(CHARTS / 'beyond_accuracy.png', dpi=150)
    plt.close(fig)


def markdown_table(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header),
                      *('| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows)])


def pct(value, digits=1):
    return f'{100 * value:.{digits}f}%'


def numbers_page(run_id, models, blend, cold):
    """The text of track_b_numbers.md."""
    final = pd.read_csv(models / 'final_test/final_test.csv')
    test, validation = (final[final['split'] == s].set_index('model') for s in ['test', 'validation'])
    ci = pd.read_csv(models / 'final_test/confidence_intervals.csv')
    ci = ci[ci['players'] == 'all players'].set_index('label')
    diff = pd.read_csv(models / 'final_test/model_differences.csv')
    diff = diff[diff['players'] == 'all players'].set_index(['model_a', 'model_b'])
    gem = pd.read_csv(models / 'gem_boost/gem_boost.csv')
    lists = pd.read_csv(models / 'beyond_accuracy/lists.csv')
    bundles = pd.read_csv(models / 'beyond_accuracy/bundles.csv')
    revenue = pd.read_csv(models / 'beyond_accuracy/revenue_scenario.csv')
    summary = json.loads((models / 'bundles_summary.json').read_text(encoding='utf-8'))
    segments = json.loads((models / 'segments/summary.json').read_text(encoding='utf-8'))
    reasons = pd.read_csv(models / 'segments/reason_mix_by_segment.csv').set_index('segment_name')

    def gap(a, b):
        r = diff.loc[(a, b)]
        return f"{100 * r['a_minus_b']:+.1f} points ({100 * r['low']:+.1f} to {100 * r['high']:+.1f})"

    out = [f'''# Track B numbers

Every Track B number used on the slides, with the file it comes from. Written by
`python docs/presentation/make_charts.py`; do not edit by hand.

Run: `{run_id}`. File paths are inside that run folder, which is on the team Drive, not on GitHub.

**hit@20** = the share of players whose hidden game is in their 20 recommendations.

## Final test

Scored once on the locked games ({int(ci['answers'].iloc[0]):,} players). Source: `models/final_test/final_test.csv`.
''',
           markdown_table(['Model', '3-9 games', '10-19', '20+', 'All players', 'NDCG@20', 'Lesser-known hits',
                           'Catalog used', 'Validation, all'],
                          [[m, *(pct(r[c]) for c in ['3-9', '10-19', '20+']), f"**{pct(r['all players'])}**",
                            f"{r['ndcg@20']:.3f}", pct(r['lesser-known hits']), pct(r['catalog used']),
                            pct(validation.loc[m, 'all players'])] for m, r in test.iterrows()]),
           '''
### How sure are we? (95% intervals)

Source: `models/final_test/confidence_intervals.csv` and `model_differences.csv`. Differences use an
unpaired interval, which is wider than a paired one would be, so these are cautious.
''',
           markdown_table(['Model', 'hit@20', '95% interval'],
                          [[m, pct(r['hit@20']), f"{pct(r['low'])} to {pct(r['high'])}"] for m, r in ci.iterrows()]),
           '',
           markdown_table(['Comparison', 'Difference (95% interval)'],
                          [['ALS - Popular', gap('ALS', 'Popular')],
                           ['Blend - Popular', gap('Blend (final)', 'Popular')],
                           ['Blend - ALS', gap('Blend (final)', 'ALS')]]),
           '''
The intervals cover which players were sampled. They say nothing about other years or other countries.

## New players (validation)

hit@20 for stand-in players left out of training, when only 1, 3, 5 or 10 of their games are known.
Source: output of `models/04_blend.html`. `models/als_cold_start/` has slightly different ALS numbers
because it was run with alpha 10, before alpha 20 was chosen; do not mix the two.
''',
           markdown_table(['Known games', 'ALS alone', 'Blend (K = 10)', 'Popular'],
                          [[n, pct(r['K=0']), pct(r['K=10']), pct(r['popularity'])] for n, r in cold.iterrows()]),
           '''
## Choosing K for the blend (validation)

ALS weight is `n / (n + K)` for a player with `n` played games. Source: `evaluation/blend_als_pop_K*__validation.json`.
K = 5 is slightly better for all players; K = 10 was chosen because it is better for new players.
''',
           markdown_table(['K', *blend.columns], [[k, *(pct(v) for v in r)] for k, r in blend.iterrows()]),
           '''
## Gem boost (validation)

Source: `models/gem_boost/gem_boost.csv`. Chosen strength: 4.
''',
           markdown_table(['Strength', 'hit@20', 'Lesser-known hits', 'Mid-band share', 'Niche share', 'Catalog used'],
                          [[int(r['strength']), pct(r['hit@20']), pct(r['hit@20 less popular']), pct(r['mid share']),
                            pct(r['niche share'], 2), pct(r['coverage'])] for _, r in gem.iterrows()]),
           '''
## Variety and reach (top-20 lists, all players)

Source: `models/beyond_accuracy/lists.csv`. Genre variety is 0 when all games in a list share the same
genres and 1 when none do.
''',
           markdown_table(['Model', 'Players served', 'Genre variety', 'Different games shown', 'Developers shown',
                           'Typical hours'],
                          [[r['model'], f"{r['players']:,}", f"{r['ild']:.2f}", f"{r['distinct_games']:,}",
                            f"{r['distinct_developers']:,}", f"{r['median_hours']:.1f}"] for _, r in lists.iterrows()]),
           '''
## Bundles

Source: `models/bundles_summary.json` and `models/beyond_accuracy/bundles.csv`. These are the bundles built
before co-play was added to the ranking; co-play only explains them.
''']
    rows = []
    for model, label in [('als_preference_weight_r64_a20_gem4', 'ALS + gem boost'), ('global_popularity', 'Popular')]:
        s = summary['models_summary'][model]
        r = summary['bundle_reason']['models'][model]
        b = bundles.set_index('model').loc[label]
        rows.append([label, f"{s['players']:,}", f"{s['bundles']:,}", f"{b['games_per_bundle']:.1f}",
                     pct(s['lesser_known_share_of_games'], 0), pct(s['fits_own_budget'], 0),
                     f"${s['median_bundle_price']:.2f}", pct(r['share_with_reason'], 0), r['median_lift']])
    rules = summary['bundle_reason']
    low = revenue[(revenue['model'] == 'ALS + gem boost') & (revenue['take_rate'] == 0.05)].iloc[0]
    out += [markdown_table(['Model', 'Players', 'Bundles', 'Games each', 'Lesser-known', 'In budget', 'Median price',
                            'With co-play reason', 'Median lift'], rows),
            f'''
- Bundle discount: {pct(summary['discount']['discount'], 0)}, the median of {summary['discount']['bundles_used']} real 3-5 game bundles.
- Co-play rules: {rules['rules']:,}, from {rules['transactions']:,} players.
- What-if, not a forecast: if 5% of players bought their top gem bundle, they would spend about
  ${low['spend']:,.0f}, with {pct(low['lesser_known_share'], 0)} going to lesser-known games
  (`models/beyond_accuracy/revenue_scenario.csv`).

## Player groups

Source: `models/segments/summary.json` and `reason_mix_by_segment.csv`. k = {segments['k']},
silhouette {segments['silhouette']:.2f}, agreement across seeds {segments['stability_ari_mean']:.2f}:
a continuum, not sharp types.
''',
            markdown_table(['Group', 'Players', 'Share', 'Popular picks in the blend'],
                           [[s['segment_name'].replace('_', ' '), f"{s['players']:,}", pct(s['share'], 0),
                             pct(reasons.loc[s['segment_name'], 'popular'], 0)] for s in segments['segments']]),
            '']
    return '\n'.join(out)


def main():
    run_id, run_dir = find_run(load_config(ROOT), after='03_user_cleaning')
    models = run_dir / 'models'
    CHARTS.mkdir(parents=True, exist_ok=True)
    for name in SAVED_CHARTS:
        shutil.copyfile(models / name, CHARTS / Path(name).name)
    cold = cold_start_table(BLEND_HTML.read_text(encoding='utf-8'))
    blend = blend_table(run_dir)
    chosen = json.loads((models / 'chosen_models.json').read_text(encoding='utf-8'))['models']
    draw_cold_start(cold)
    draw_gem_boost(pd.read_csv(models / 'gem_boost/gem_boost.csv'),
                   pd.read_csv(models / 'final_test/final_test.csv')
                   .query("model == 'Popular' and split == 'validation'")['all players'].iloc[0])
    draw_reach(pd.read_csv(models / 'beyond_accuracy/lists.csv'))
    draw_blend(blend, next(m['params']['k_weight'] for m in chosen if m.get('default')))
    (HERE / 'track_b_numbers.md').write_text(numbers_page(run_id, models, blend, cold), encoding='utf-8')
    print(f'Run {run_id} | charts in {CHARTS} | numbers in {HERE / "track_b_numbers.md"}')


if __name__ == '__main__':
    main()
