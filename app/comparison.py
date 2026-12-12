"""Comparison logic without Streamlit: the headline numbers and findings, the bundle comparison, and the
selector options and two tables of the detailed results. The Comparison page calls these;
tests/test_app_comparison.py tests them.

Accuracy (hit rate, NDCG) depends on split, K, answer set and evaluation group.
Beyond-accuracy (coverage, band shares, novelty) is computed once per (model,
split, K) over every player's list; the export repeats it on every row, and
this module reads it from the ``all players`` rows.
"""
from dataclasses import dataclass

import pandas as pd

from app.bundles import GEM_BANDS, PREFERRED_BUNDLE_MODEL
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


# ---------------------------------------------------------------------------
# Headline results: one row per model, all players

BASELINE_MODEL = 'global_popularity'  # recommending the same most-played games to everyone
HEADLINE_COLUMNS = ['model', 'Model', 'Hit rate', 'Less popular hit rate', 'Catalog coverage', 'Lesser-known share']


def headline_split(metrics: pd.DataFrame) -> str:
    """The test split (the final results) when it is there, else validation."""
    return 'test' if 'test' in set(metrics['split']) else DEFAULT_SPLIT


def headline_table(metrics: pd.DataFrame, names: list, labels: dict, split: str, k: int = DEFAULT_K) -> pd.DataFrame:
    """Accuracy and discovery per model (HEADLINE_COLUMNS) over all players, in model order.

    'Less popular hit rate' counts only hidden games outside the popular band;
    'Lesser-known share' is the share of recommended games outside it.
    """
    rows = metrics[(metrics['split'] == split) & (metrics['k'] == k) & (metrics['eval_group'] == ALL_PLAYERS)]
    every = _ordered(rows[rows['answer_set'] == 'all'], names).set_index('model')
    less = rows[rows['answer_set'] == 'less_popular'].set_index('model')['hit_rate'].reindex(every.index)
    return pd.DataFrame({
        'model': every.index.tolist(),
        'Model': [labels[m] for m in every.index],
        'Hit rate': every['hit_rate'].astype(float).tolist(),
        'Less popular hit rate': less.astype(float).tolist(),
        'Catalog coverage': every['catalog_coverage'].astype(float).tolist(),
        'Lesser-known share': (every['mid_share'] + every['little_known_share']).astype(float).tolist(),
    }, columns=HEADLINE_COLUMNS)


def model_contrasts(table: pd.DataFrame) -> list:
    """Compare the selected ALS variants with their baselines on the same split."""
    models = table.set_index('model')
    als = PREFERRED_BUNDLE_MODEL.split('_gem')[0]
    if not {als, PREFERRED_BUNDLE_MODEL, BASELINE_MODEL}.issubset(models.index):
        return []
    plain, boosted, popular = (models.loc[m] for m in (als, PREFERRED_BUNDLE_MODEL, BASELINE_MODEL))
    if any(row.isna().any() for row in (plain, boosted, popular)):
        return []
    if min(popular['Hit rate'], plain['Less popular hit rate'], popular['Catalog coverage']) <= 0:
        return []
    change = plain['Hit rate'] / popular['Hit rate'] - 1
    discovery = boosted['Less popular hit rate'] / plain['Less popular hit rate']
    coverage = boosted['Catalog coverage'] / popular['Catalog coverage']
    return [
        ('Relative hit rate', f'{change:+.1%}', f'ALS {plain["Hit rate"]:.2%} vs. Popular {popular["Hit rate"]:.2%}'),
        ('Lesser-known hit rate', f'{discovery:.2f}×',
         f'Boosted ALS {boosted["Less popular hit rate"]:.2%} vs. ALS {plain["Less popular hit rate"]:.2%}'),
        ('Catalog coverage', f'{coverage:.1f}×',
         f'Boosted ALS {boosted["Catalog coverage"]:.2%} vs. Popular {popular["Catalog coverage"]:.2%}'),
    ]


def key_findings(table: pd.DataFrame, default_model: str | None, k: int = DEFAULT_K) -> list:
    """(heading, big value, sentence) for the most accurate model, the best one at discovery and the default.

    Everything is worked out from ``table`` (headline_table), so the text
    always matches the export shown.
    """
    found = []
    base = table[table['model'] == BASELINE_MODEL]

    def versus(column, model):
        if base.empty or model == BASELINE_MODEL or pd.isna(base[column].iat[0]):
            return '.'
        return f', against {base[column].iat[0]:.1%} for {base["Model"].iat[0]}.'

    for heading, column, what in [('Most accurate', 'Hit rate', 'hidden games'),
                                  ('Best at discovery', 'Less popular hit rate', 'less popular hidden games')]:
        if table[column].notna().any():
            best = table.loc[table[column].idxmax()]
            found.append((heading, best['Model'],
                          f'Its top {k} lists contain {best[column]:.1%} of the {what}{versus(column, best["model"])}'))
    chosen = table[table['model'] == default_model]
    if len(chosen) and chosen[['Hit rate', 'Less popular hit rate']].notna().all(axis=None):
        row = chosen.iloc[0]
        found.append(('Used for Recommended Games', row['Model'],
                      f'It finds {row["Hit rate"]:.1%} of all hidden games and {row["Less popular hit rate"]:.1%} of '
                      'the less popular ones.'))
    return found


# ---------------------------------------------------------------------------
# Bundles: what each model's bundles contain

BUNDLE_COLUMNS = ['Model', 'Players with bundles', 'Bundles', 'Within budget', 'Median price', 'Different games',
                  'Lesser-known games', 'With a co-play reason']


def bundle_comparison(bundles: pd.DataFrame, games: pd.DataFrame, names: list, labels: dict,
                      players: int) -> pd.DataFrame:
    """One row per model that has bundles (BUNDLE_COLUMNS), over the exported players.

    Shares are fractions rounded to 0.1%: 'Players with bundles' of ``players``; 'Within
    budget' of bundles built without widening the player's budget;
    'Lesser-known games' of the games in bundles.
    """
    bands = games.set_index('item_id')['popularity_band']
    out = []
    for model in [m for m in names if m in set(bundles['model'])]:
        rows = bundles[bundles['model'] == model]
        each = rows.drop_duplicates(['user_id', 'bundle_rank'])
        out.append({
            'Model': labels[model],
            'Players with bundles': round(rows['user_id'].nunique() / players, 3) if players else 0.0,
            'Bundles': len(each),
            'Within budget': round(float((~each['budget_widened'].astype(bool)).mean()), 3),
            'Median price': float(each['bundle_price'].median()),
            'Different games': int(rows['item_id'].nunique()),
            'Lesser-known games': round(float(rows['item_id'].map(bands).isin(GEM_BANDS).mean()), 3),
            'With a co-play reason': round(float(each['bundle_reason'].notna().mean()), 3),
        })
    return pd.DataFrame(out, columns=BUNDLE_COLUMNS)
