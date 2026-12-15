# %% [markdown]
# # Confidence intervals for the final test
#
# How much of each final-test number could be luck of which players we have?
#
# - **Each model:** hit@20 with a 95% Wilson interval, per player group.
# - **Model against model:** the difference with an **unpaired** 95% interval. Both
#   models were scored on the same players, so a paired interval would be narrower.
#   It needs hits per player, which were not saved, and the test is not scored again.
#   The unpaired interval is the conservative choice.
#
# Reads only saved results: `<run>/evaluation/*__test.json`,
# `<run>/models/final_test/final_test.csv` and `<run>/models/chosen_models.json`.
# It never opens the hidden games and does not start Spark.
#
# Writes `confidence_intervals.csv`, `model_differences.csv` and
# `confidence_intervals.png` to `<run>/models/final_test/`, and copies the chart to
# `docs/presentation/charts/`.

# %%
import json
import shutil
import sys
from itertools import combinations
from pathlib import Path

ROOT = next(p for p in [Path.cwd().resolve(), *Path.cwd().resolve().parents]
            if (p / 'config/local.example.json').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from cleaning.common import find_run, load_config
from models import insights

# %% [markdown]
# ## 1. Load the saved test results

# %%
if __name__ == "__main__":
    GROUPS = ['3-9', '10-19', '20+', 'all players']
    config = load_config(ROOT)
    run_id, run_dir = find_run(config, after='03_user_cleaning')
    out = run_dir / 'models' / 'final_test'
    chosen = json.loads((run_dir / 'models' / 'chosen_models.json').read_text(encoding='utf-8'))['models']
    rows = []
    for m in chosen:
        saved = json.loads((run_dir / 'evaluation' / f"{m['model']}__test.json").read_text(encoding='utf-8'))
        for r in saved['metrics']:
            if r['answer_set'] == 'all' and r['players'] in GROUPS:
                low, high = insights.wilson_interval(r['hit@20'], r['answers'])
                rows.append({'model': m['model'], 'label': m['label'], 'players': r['players'],
                             'answers': r['answers'], 'hit@20': r['hit@20'], 'low': low, 'high': high})
    intervals = pd.DataFrame(rows)
    assert len(intervals) == len(chosen) * len(GROUPS), 'a model or player group is missing'

    # the JSON files and the final test table must tell the same story
    table = pd.read_csv(out / 'final_test.csv').query("split == 'test'")
    overall = intervals[intervals['players'] == 'all players']['hit@20'].to_numpy()
    assert abs(table['all players'].to_numpy() - overall).max() < 1e-9, 'final_test.csv differs from the JSON files'
    print(f'Run {run_id} | {len(chosen)} models | {int(intervals["answers"].max()):,} players')

# %% [markdown]
# ## 2. Hit rate per model and group

# %%
if __name__ == "__main__":
    intervals.to_csv(out / 'confidence_intervals.csv', index=False)
    text = intervals.assign(shown=[f'{100 * p:.1f}% ({100 * l:.1f}-{100 * h:.1f})' for p, l, h in
                                   zip(intervals['hit@20'], intervals['low'], intervals['high'])])
    labels = [m['label'] for m in chosen]
    print(text.pivot(index='label', columns='players', values='shown').loc[labels, GROUPS].to_string())

# %% [markdown]
# ## 3. Model against model
#
# `clear` is yes when the whole conservative interval is on one side of zero.

# %%
if __name__ == "__main__":
    rows = []
    for group in GROUPS:
        part = intervals[intervals['players'] == group].set_index('label')
        for b, a in combinations(labels, 2):
            diff, low, high = insights.unpaired_difference(part.loc[a, 'hit@20'], part.loc[a, 'answers'],
                                                           part.loc[b, 'hit@20'], part.loc[b, 'answers'])
            rows.append({'players': group, 'model_a': a, 'model_b': b, 'a_minus_b': diff, 'low': low, 'high': high,
                         'clear': 'yes' if low > 0 or high < 0 else 'no'})
    differences = pd.DataFrame(rows)
    differences.to_csv(out / 'model_differences.csv', index=False)
    shown = differences.copy()
    shown[['a_minus_b', 'low', 'high']] = (100 * shown[['a_minus_b', 'low', 'high']]).round(2)
    print('Differences in points, unpaired (conservative) 95% interval')
    print(shown.to_string(index=False))

# %%
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    part = intervals[intervals['players'] == 'all players'].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.errorbar(100 * part['hit@20'], part['label'], fmt='o', capsize=5, color='#1f77b4',
                xerr=[100 * (part['hit@20'] - part['low']), 100 * (part['high'] - part['hit@20'])])
    for y, (p, l, h) in enumerate(zip(part['hit@20'], part['low'], part['high'])):
        ax.annotate(f'{100 * p:.1f}%  ({100 * l:.1f}-{100 * h:.1f})', (100 * p, y), xytext=(0, 9),
                    textcoords='offset points', ha='center', fontsize=9)
    ax.set_xlim(20, 42)
    ax.set_ylim(-0.5, len(part) - 0.4)
    ax.set_xlabel('Hit rate @20 (%), axis starts at 20')
    ax.set_title(f'Final test with 95% intervals ({int(part["answers"].iloc[0]):,} players)')
    ax.grid(axis='x', alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / 'confidence_intervals.png', dpi=150)
    charts = ROOT / 'docs' / 'presentation' / 'charts'
    charts.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / 'confidence_intervals.png', charts / 'confidence_intervals.png')
    print('Saved:', out)
    plt.show()
