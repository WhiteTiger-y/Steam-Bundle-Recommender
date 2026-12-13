"""Co-play rules (FP-Growth) and the one-line `bundle_reason` of each bundle.

Used by models/07_bundles (which games go together, see models/bundles.Compatibility)
and models/08_bundle_rules (the reason line). Rules are mined once per run:
`load_or_mine` reads `<run>/models/bundle_rules/` when it is there.

Rules come from Spark MLlib FP-Growth over training players' libraries:

- one transaction per player: the games they have played (`play_status ==
  'played'`) that can be bundled and have a price, limited to their `TOP_K`
  most-played games (long collector libraries make FP-Growth explode and say
  little about taste);
- itemsets seen in at least `MIN_SUPPORT` of transactions;
- only rules with one game on each side are kept (`A -> C`: "players who play A
  also play C"), with lift >= `MIN_LIFT` and confidence >= `MIN_CONFIDENCE`, so
  every reason is a single readable line that names a real share of players.

A bundle gets the strongest rule whose two games are both in it: a rule that
involves a lesser-known game first (it explains the pick the player is least
likely to know), then the highest lift, then the highest confidence. Both
directions of a pair have the same lift, so the confidence picks the direction
that reads better. Bundles with no such rule keep `bundle_reason` empty.
"""
import json
import time
from pathlib import Path

import pandas as pd

from models.bundles import GEM_BANDS

TOP_K = 30            # most-played games per player that form a transaction
MIN_SUPPORT = 0.0005  # share of transactions an itemset must appear in (about 30 players)
MIN_LIFT = 1.5        # rules weaker than this are not used as reasons
MIN_CONFIDENCE = 0.1  # at least 10% of the players of A also play C
RULE_COLUMNS = ['antecedent_item_id', 'consequent_item_id', 'support', 'confidence', 'lift']
BUNDLE_KEY = ['user_id', 'model', 'bundle_rank']


# ---------------------------------------------------------------------------
# Mining (Spark)
# ---------------------------------------------------------------------------

def transactions(interactions, games, top_k=TOP_K):
    """One row per player: `items`, their `top_k` most-played priced, bundleable games (2 or more).

    `interactions` needs user_id, item_id, playtime_min, play_status; `games`
    needs item_id, can_bundle, list_price.
    """
    from pyspark.sql import Window, functions as F

    usable = games.where(F.col('can_bundle') & (F.col('list_price') > 0)).select('item_id')
    played = (interactions.where(F.col('play_status') == 'played')
              .select('user_id', 'item_id', 'playtime_min').dropDuplicates(['user_id', 'item_id'])
              .join(usable, 'item_id'))
    order = Window.partitionBy('user_id').orderBy(F.desc('playtime_min'), 'item_id')
    return (played.withColumn('_rank', F.row_number().over(order)).where(F.col('_rank') <= top_k)
            .groupBy('user_id').agg(F.collect_list('item_id').alias('items'))
            .where(F.size('items') >= 2))


def mine_rules(baskets, min_support=MIN_SUPPORT, min_lift=MIN_LIFT, min_confidence=MIN_CONFIDENCE):
    """FP-Growth over `baskets` (column `items`): single-game rules above `min_lift` and `min_confidence` (Spark)."""
    from pyspark.ml.fpm import FPGrowth
    from pyspark.sql import functions as F

    model = FPGrowth(itemsCol='items', minSupport=min_support, minConfidence=min_confidence).fit(baskets)
    return (model.associationRules
            .where((F.size('antecedent') == 1) & (F.col('lift') >= min_lift))
            .select(F.col('antecedent')[0].alias('antecedent_item_id'),
                    F.col('consequent')[0].alias('consequent_item_id'),
                    'support', 'confidence', 'lift'))


SETTINGS = {'top_k': TOP_K, 'min_support': MIN_SUPPORT, 'min_lift': MIN_LIFT, 'min_confidence': MIN_CONFIDENCE,
            'source': 'features/train_visible_interactions (played)'}
INFO = '_info.json'  # next to the rules; Parquet readers skip names starting with "_"


def load_or_mine(run_dir, config):
    """(rules, info) of a run: the saved ones, else mined with Spark and saved.

    Delete `<run>/models/bundle_rules/` to mine again, for example after changing
    the settings above. info: the settings and the number of transactions, or {}
    for rules saved without it.
    """
    folder = Path(run_dir) / 'models' / 'bundle_rules'
    if any(folder.glob('*.parquet')):
        info = json.loads((folder / INFO).read_text(encoding='utf-8')) if (folder / INFO).is_file() else {}
        rules = pd.read_parquet(folder)
        missing = [c for c in RULE_COLUMNS if c not in rules.columns]
        if missing:
            raise ValueError(f'{folder} has no columns {missing}')
        print(f'{len(rules):,} co-play rules read from {folder}')
        return rules, info
    from cleaning.common import start_spark
    started = time.time()
    spark = start_spark(config, 'SteamBundleRules')
    try:
        read = lambda name: spark.read.parquet(str(Path(run_dir) / 'features' / name))
        baskets = transactions(read('train_visible_interactions'), read('game_popularity')).cache()
        info = {**SETTINGS, 'transactions': baskets.count()}
        rules = mine_rules(baskets).toPandas()
    finally:
        spark.stop()
    folder.mkdir(parents=True, exist_ok=True)
    rules.to_parquet(folder / 'part-0.parquet', index=False)
    (folder / INFO).write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(f"{len(rules):,} co-play rules from {info['transactions']:,} transactions | {time.time() - started:.0f}s")
    return rules, info


# ---------------------------------------------------------------------------
# Matching rules to bundles (pandas)
# ---------------------------------------------------------------------------

def bundle_rules(rows, rules, bands, gem_bands=GEM_BANDS):
    """The chosen rule per bundle: BUNDLE_KEY + RULE_COLUMNS, one row per bundle that has a rule.

    `rows` holds one row per bundle game (BUNDLE_KEY + item_id); `bands` maps
    item_id -> popularity band.
    """
    games = rows[BUNDLE_KEY + ['item_id']]
    pairs = games.merge(rules[RULE_COLUMNS], left_on='item_id', right_on='antecedent_item_id')
    pairs = pairs.merge(games.rename(columns={'item_id': 'consequent_item_id'}),
                        on=BUNDLE_KEY + ['consequent_item_id'])
    if pairs.empty:
        return pd.DataFrame(columns=BUNDLE_KEY + RULE_COLUMNS)
    pairs['_gem'] = (pairs['antecedent_item_id'].map(bands).isin(gem_bands)
                     | pairs['consequent_item_id'].map(bands).isin(gem_bands))
    pairs = pairs.sort_values(BUNDLE_KEY + ['_gem', 'lift', 'confidence', 'antecedent_item_id',
                                            'consequent_item_id'],
                              ascending=[True] * len(BUNDLE_KEY) + [False, False, False, True, True])
    return pairs.drop_duplicates(BUNDLE_KEY)[BUNDLE_KEY + RULE_COLUMNS].reset_index(drop=True)


def reason_text(antecedent, consequent, confidence, lift):
    """'Players who play A are 3.2x as likely to also play C (18% of them do).'"""
    return (f'Players who play {antecedent} are {lift:.1f}x as likely to also play {consequent} '
            f'({confidence:.0%} of them do).')


def add_bundle_reasons(rows, chosen, names):
    """`rows` with `bundle_reason` filled from `chosen` (see bundle_rules); `names` maps item_id -> name."""
    text = chosen.assign(bundle_reason=[
        reason_text(names.get(a, a), names.get(c, c), conf, lift)
        for a, c, conf, lift in zip(chosen['antecedent_item_id'], chosen['consequent_item_id'],
                                    chosen['confidence'], chosen['lift'])])
    out = rows.drop(columns='bundle_reason', errors='ignore').merge(
        text[BUNDLE_KEY + ['bundle_reason']], on=BUNDLE_KEY, how='left')
    out['bundle_reason'] = out['bundle_reason'].astype('string')
    return out[list(rows.columns) if 'bundle_reason' in rows.columns else list(out.columns)]


def reason_summary(rows, chosen):
    """Share of bundles with a reason, per model, and the median lift / confidence of the rules used."""
    bundles_per_model = rows[BUNDLE_KEY].drop_duplicates().groupby('model').size()
    used = chosen.groupby('model')
    return {model: {'bundles': int(total),
                    'with_reason': int(used.size().get(model, 0)),
                    'share_with_reason': round(used.size().get(model, 0) / total, 4),
                    'median_lift': (round(float(used['lift'].median()[model]), 2)
                                    if model in used.groups else None),
                    'median_confidence': (round(float(used['confidence'].median()[model]), 4)
                                          if model in used.groups else None)}
            for model, total in bundles_per_model.items()}
