"""Model comparison logic without Streamlit: the selector options and the two tables built from ``metrics``
and ``models``. The Model comparison page calls these; tests/test_app_comparison.py tests them.

Accuracy (hit rate, NDCG) depends on split, K, answer set and evaluation group.
Beyond-accuracy (coverage, band shares, novelty) is computed once per (model,
split, K) over every player's list; the export repeats it on every row, and
this module reads it from the ``all players`` rows.
"""
from dataclasses import dataclass

import pandas as pd

from app.contract import ALL_PLAYERS, ANSWER_SETS, SPLITS
from app.recommendations import model_choices

DEFAULT_SPLIT = 'validation'
DEFAULT_K = 20
DEFAULT_ANSWER_SET = 'all'
SPLIT_LABELS = {'validation': 'Validation', 'test': 'Test (final results)'}
ANSWER_SET_LABELS = {
    'all': 'All hidden games',
    'recommendable': 'Recommendable hidden games',
    'bundle': 'Bundle-ready hidden games',
    'strong': 'Strongly liked hidden games',
    'less_popular': 'Less popular hidden games',
}
ANSWER_SET_HELP = {  # cleaning/03_user_cleaning.py, the answer sets
    'all': 'Every hidden played game: will the player play it?',
    'recommendable': 'Hidden games we allow ourselves to recommend; the ceiling for any model.',
    'bundle': 'Hidden games with a known price, the only ones a budgeted bundle can contain.',
    'strong': 'Hidden games the player played a lot: will the player like it?',
    'less_popular': 'Hidden games outside the popular band: does the lesser-known part find games people play?',
}
ACCURACY_COLUMNS = ['Model', 'Hit rate', 'NDCG', 'Answers']
BEYOND_COLUMNS = ['Model', 'Catalog coverage', 'Popular', 'Mid', 'Little-known', 'Novelty (bits)']


@dataclass(frozen=True)
class Options:
    splits: list        # in SPLITS order, only those with rows
    ks: list            # ascending
    answer_sets: list   # in ANSWER_SETS order, only those with rows
    eval_groups: list   # 'all players' first, then the run's groups in order, only those with rows

    def default(self, values: list, preferred) -> int:
        """Index of ``preferred`` in ``values``, else 0."""
        return values.index(preferred) if preferred in values else 0


def options(metrics: pd.DataFrame, run_groups: tuple) -> Options:
    """The selector values present in ``metrics``; groups ordered as the run names them."""
    present = set(metrics['eval_group'])
    known = [ALL_PLAYERS, *run_groups]
    return Options(
        splits=[s for s in SPLITS if s in set(metrics['split'])],
        ks=sorted(int(k) for k in metrics['k'].unique()),
        answer_sets=[a for a in ANSWER_SETS if a in set(metrics['answer_set'])],
        eval_groups=[g for g in known if g in present] + sorted(present - set(known)),
    )


def model_order(models: pd.DataFrame, metrics: pd.DataFrame) -> tuple[list, dict]:
    """Model names in picker order with their labels; models missing from ``models`` come last, by name.

    With an empty ``models`` table (older exports) every model is labelled by its name.
    """
    choices = model_choices(models)
    names, labels = (list(choices.names), dict(choices.labels)) if choices else ([], {})
    for name in sorted(set(metrics['model']) - set(names)):
        names.append(name)
        labels[name] = name
    return names, labels


def _ordered(rows: pd.DataFrame, names: list) -> pd.DataFrame:
    position = {name: i for i, name in enumerate(names)}
    return rows.assign(_pos=rows['model'].map(position)).sort_values('_pos', kind='stable')


def accuracy_table(metrics: pd.DataFrame, names: list, labels: dict, split: str, k: int, answer_set: str,
                   eval_group: str) -> pd.DataFrame:
    """Hit rate and NDCG at K per model (ACCURACY_COLUMNS), in model order; null when there were no answers."""
    rows = metrics[(metrics['split'] == split) & (metrics['k'] == k) & (metrics['answer_set'] == answer_set)
                   & (metrics['eval_group'] == eval_group)]
    rows = _ordered(rows, names)
    return pd.DataFrame({
        'Model': [labels[m] for m in rows['model']],
        'Hit rate': rows['hit_rate'].to_list(),
        'NDCG': rows['ndcg'].to_list(),
        'Answers': rows['answers'].astype(int).to_list(),
    }, columns=ACCURACY_COLUMNS)


def beyond_table(metrics: pd.DataFrame, names: list, labels: dict, split: str, k: int) -> pd.DataFrame:
    """Coverage, band shares and novelty at K per model (BEYOND_COLUMNS), from the 'all players' rows.

    Models without beyond-accuracy numbers are left out.
    """
    rows = metrics[(metrics['split'] == split) & (metrics['k'] == k) & (metrics['eval_group'] == ALL_PLAYERS)]
    rows = rows.dropna(subset=['catalog_coverage', 'popular_share', 'novelty_bits'], how='all')
    rows = _ordered(rows.drop_duplicates('model'), names)
    return pd.DataFrame({
        'Model': [labels[m] for m in rows['model']],
        'Catalog coverage': rows['catalog_coverage'].to_list(),
        'Popular': rows['popular_share'].to_list(),
        'Mid': rows['mid_share'].to_list(),
        'Little-known': rows['little_known_share'].to_list(),
        'Novelty (bits)': rows['novelty_bits'].to_list(),
    }, columns=BEYOND_COLUMNS)
