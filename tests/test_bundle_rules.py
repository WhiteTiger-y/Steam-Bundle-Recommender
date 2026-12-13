"""FP-Growth co-play rules and bundle_reason (models/bundle_rules.py)."""
import pandas as pd
import pytest

from models import bundle_rules


def games_frame(spark):
    return spark.createDataFrame(
        [('a', True, 10.0), ('b', True, 5.0), ('c', True, 5.0), ('free', True, 0.0), ('dlc', False, 3.0)],
        ['item_id', 'can_bundle', 'list_price'])


def test_transactions_keep_played_priced_bundleable_top_k(spark):
    interactions = spark.createDataFrame(
        [('u1', 'a', 300.0, 'played'), ('u1', 'b', 200.0, 'played'), ('u1', 'c', 100.0, 'played'),
         ('u1', 'free', 900.0, 'played'), ('u1', 'dlc', 900.0, 'played'),
         ('u2', 'a', 50.0, 'played'), ('u2', 'b', 0.0, 'unplayed'),      # one played game: no transaction
         ('u3', 'b', 10.0, 'played'), ('u3', 'c', 20.0, 'played')],
        ['user_id', 'item_id', 'playtime_min', 'play_status'])
    got = {r['user_id']: sorted(r['items']) for r in
           bundle_rules.transactions(interactions, games_frame(spark), top_k=2).collect()}
    assert got == {'u1': ['a', 'b'], 'u3': ['b', 'c']}


def test_mine_rules_single_game_rules_above_min_lift(spark):
    baskets = spark.createDataFrame(
        [(['a', 'b'],), (['a', 'b'],), (['a', 'b', 'c'],), (['c', 'd'],), (['c', 'd'],), (['d'],)], ['items'])
    rules = bundle_rules.mine_rules(baskets, min_support=0.3, min_lift=1.5).toPandas()
    assert list(rules.columns) == bundle_rules.RULE_COLUMNS
    pairs = set(zip(rules['antecedent_item_id'], rules['consequent_item_id']))
    assert pairs == {('a', 'b'), ('b', 'a')}   # c <-> d: confidence 2/3, lift 1.33 < 1.5
    ab = rules[(rules['antecedent_item_id'] == 'a') & (rules['consequent_item_id'] == 'b')].iloc[0]
    assert ab['confidence'] == pytest.approx(1.0)
    assert ab['lift'] == pytest.approx(2.0)


def bundle_frame():
    return pd.DataFrame({
        'user_id': ['u'] * 4 + ['v'] * 3,
        'model': ['m'] * 7,
        'bundle_rank': [1] * 4 + [1] * 3,
        'item_id': ['pop', 'gem1', 'gem2', 'pop2', 'pop', 'x', 'y'],
        'bundle_reason': pd.array([None] * 7, dtype='string'),
    })


RULES = pd.DataFrame({
    'antecedent_item_id': ['pop', 'pop', 'gem1', 'pop', 'pop'],
    'consequent_item_id': ['pop2', 'gem1', 'gem2', 'gem2', 'other'],
    'support': [0.1, 0.01, 0.01, 0.01, 0.1],
    'confidence': [0.5, 0.2, 0.3, 0.1, 0.9],
    'lift': [9.0, 3.0, 4.0, 3.0, 9.0],
})
BANDS = pd.Series({'pop': 'popular', 'pop2': 'popular', 'gem1': 'mid', 'gem2': 'niche', 'x': 'mid', 'y': 'mid'})


def test_bundle_rules_prefers_rules_to_lesser_known_games_then_lift():
    chosen = bundle_rules.bundle_rules(bundle_frame(), RULES, BANDS)
    # pop -> pop2 has the highest lift but leads to a popular game; gem1 -> gem2 wins over pop -> gem1/gem2.
    # Bundle v has no rule inside it (pop -> other is not in the bundle).
    assert len(chosen) == 1
    row = chosen.iloc[0]
    assert (row['user_id'], row['antecedent_item_id'], row['consequent_item_id']) == ('u', 'gem1', 'gem2')


def test_bundle_rules_ties_break_on_confidence():
    rules = RULES.assign(lift=[1.0, 3.0, 3.0, 3.0, 1.0])
    chosen = bundle_rules.bundle_rules(bundle_frame(), rules, BANDS)
    assert (chosen.iloc[0]['antecedent_item_id'], chosen.iloc[0]['consequent_item_id']) == ('gem1', 'gem2')


def test_bundle_rules_without_matches_is_empty():
    chosen = bundle_rules.bundle_rules(bundle_frame(), RULES.iloc[[4]], BANDS)
    assert chosen.empty
    assert list(chosen.columns) == bundle_rules.BUNDLE_KEY + bundle_rules.RULE_COLUMNS


def test_add_bundle_reasons_fills_text_per_bundle_and_keeps_rows():
    rows = bundle_frame()
    chosen = bundle_rules.bundle_rules(rows, RULES, BANDS)
    out = bundle_rules.add_bundle_reasons(rows, chosen, {'gem1': 'Gem One', 'gem2': 'Gem Two'})
    assert list(out.columns) == list(rows.columns)
    assert len(out) == len(rows)
    assert str(out['bundle_reason'].dtype) == 'string'
    text = out.loc[out['user_id'] == 'u', 'bundle_reason'].unique()
    assert list(text) == ['Players who play Gem One are 4.0x as likely to also play Gem Two (30% of them do).']
    assert out.loc[out['user_id'] == 'v', 'bundle_reason'].isna().all()


def test_reason_summary_counts_bundles_with_a_reason():
    rows = bundle_frame()
    chosen = bundle_rules.bundle_rules(rows, RULES, BANDS)
    info = bundle_rules.reason_summary(rows, chosen)
    assert info == {'m': {'bundles': 2, 'with_reason': 1, 'share_with_reason': 0.5,
                          'median_lift': 4.0, 'median_confidence': 0.3}}


def test_bundle_rules_counts_a_lesser_known_game_on_either_side():
    rules = pd.DataFrame({'antecedent_item_id': ['gem1', 'pop', 'pop'], 'consequent_item_id': ['pop', 'gem1', 'pop2'],
                          'support': [0.01, 0.01, 0.1], 'confidence': [0.4, 0.1, 0.9], 'lift': [3.0, 3.0, 9.0]})
    chosen = bundle_rules.bundle_rules(bundle_frame(), rules, BANDS)
    # Same pair both ways (same lift): the direction with the higher confidence wins; pop -> pop2 has no gem.
    assert (chosen.iloc[0]['antecedent_item_id'], chosen.iloc[0]['consequent_item_id']) == ('gem1', 'pop')


def test_mine_rules_drops_low_confidence_rules(spark):
    baskets = spark.createDataFrame([(['a', 'b'],)] * 2 + [(['a'],)] * 8 + [(['c'],)] * 10, ['items'])
    rules = bundle_rules.mine_rules(baskets, min_support=0.05, min_lift=1.0, min_confidence=0.5).toPandas()
    # a -> b: confidence 0.2 (dropped); b -> a: confidence 1.0, lift 2.0 (kept)
    assert list(zip(rules['antecedent_item_id'], rules['consequent_item_id'])) == [('b', 'a')]


def test_saved_rules_are_read_not_mined_again(tmp_path, monkeypatch):
    from cleaning import common
    monkeypatch.setattr(common, 'start_spark', lambda *a: pytest.fail('mined although rules are saved'))
    folder = tmp_path / 'models' / 'bundle_rules'
    folder.mkdir(parents=True)
    RULES.to_parquet(folder / 'part-0.parquet', index=False)
    rules, info = bundle_rules.load_or_mine(tmp_path, {})          # rules from a teammate, without _info.json
    pd.testing.assert_frame_equal(rules, RULES)
    assert info == {}
    (folder / bundle_rules.INFO).write_text('{"transactions": 5}')
    rules, info = bundle_rules.load_or_mine(tmp_path, {})
    assert len(rules) == len(RULES) and info == {'transactions': 5}
