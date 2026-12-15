"""Bundle builder (models/bundles.py): discounts, budgets, one player's bundles, the shared list, checks."""
import numpy as np
import pandas as pd
import pytest

from models import bundles
from models.reasons import REASON_TYPES


def record(price, final, ids):
    return {'bundle_price': f'${price:.2f}', 'bundle_final_price': f'${final:.2f}',
            'items': [{'item_id': i} for i in ids]}


def test_real_bundle_discounts_uses_game_only_bundles_of_three_to_five():
    roles = {str(i): 'game' for i in range(1, 20)} | {'99': 'dlc'}
    records = [
        record(100, 80, ['1', '2', '3']),          # 20%, 3 games
        record(100, 70, ['4', '5', '6', '7']),     # 30%, 4 games
        record(100, 60, ['8', '9', '10', '11']),   # 40%, 4 games
        record(100, 10, ['1', '99', '2']),         # has DLC: ignored
        record(100, 10, ['1', '2']),               # 2 games: ignored
        record(100, 10, [str(i) for i in range(1, 8)]),  # 7 games: ignored
        {'bundle_price': None, 'bundle_final_price': '$1', 'items': [{'item_id': '1'}]},  # no price: ignored
    ]
    info = bundles.real_bundle_discounts(records, roles)
    assert info['discount'] == pytest.approx(0.30)
    assert info['bundles_used'] == 3
    assert info['by_size'][4] == {'bundles': 2, 'median': pytest.approx(0.35)}


def test_real_bundle_discounts_fails_without_usable_bundles():
    with pytest.raises(ValueError):
        bundles.real_bundle_discounts([record(10, 9, ['1', '2'])], {'1': 'game', '2': 'game'})


def test_budget_bands_personal_and_default():
    owned = pd.DataFrame({
        'user_id': ['a'] * 4 + ['b'] * 2 + ['c'],
        'list_price': [10.0, 10.0, 20.0, 20.0, 5.0, 0.0, np.nan],
    })
    out = bundles.budget_bands(['a', 'b', 'c', 'd'], owned).set_index('user_id')
    assert out.loc['a', 'budget_source'] == 'own_library'
    assert (out.loc['a', 'budget_low'], out.loc['a', 'budget_high']) == (40.0, 80.0)   # 10 x 4, 20 x 4
    for user in ['b', 'c', 'd']:   # too few paid games, none, or nothing owned
        assert out.loc[user, 'budget_source'] == 'all_players'
    assert (out['budget_high'] >= out['budget_low']).all()


def candidates(rows):
    """rows: (price, band, anchor) in rank order."""
    prices = np.array([r[0] for r in rows], dtype=float)
    gem = np.array([r[1] in bundles.GEM_BANDS for r in rows])
    anchor = np.array([r[2] for r in rows])
    items = np.array([f'g{i}' for i in range(len(rows))], dtype=object)
    return items, prices, anchor, gem


def test_one_bundle_is_anchor_plus_lesser_known_inside_the_budget():
    items, prices, anchor, gem = candidates([
        (10, 'popular', True), (10, 'popular', True), (10, 'niche', False),
        (10, 'mid', False), (10, 'niche', False), (10, 'mid', False)])
    found = bundles.player_bundles(items, prices, anchor, gem, low=20, high=40, discount=0.0, n_bundles=1)
    assert len(found) == 1
    picks = found[0]['positions']
    assert picks[0] == 0 and anchor[picks[0]]
    assert list(picks[1:]) == [2, 3, 4]      # best-ranked lesser-known games, up to 4 games
    assert not found[0]['widened']


def test_no_more_than_two_popular_games_and_no_game_reused():
    rows = [(5, 'popular', True)] * 6 + [(5, 'mid', False)] * 6
    items, prices, anchor, gem = candidates(rows)
    found = bundles.player_bundles(items, prices, anchor, gem, low=0, high=100, discount=0.25)
    used = [p for b in found for p in b['positions']]
    assert len(used) == len(set(used))
    for b in found:
        assert sum(not gem[p] for p in b['positions']) <= bundles.MAX_POPULAR
        assert 3 <= len(b['positions']) <= 5


def test_only_popular_candidates_give_no_bundle():
    items, prices, anchor, gem = candidates([(10, 'popular', True)] * 8)
    assert bundles.player_bundles(items, prices, anchor, gem, low=0, high=100, discount=0.0) == []


def test_budget_is_widened_when_nothing_fits_and_flagged():
    items, prices, anchor, gem = candidates([(30, 'popular', True), (30, 'mid', False), (30, 'niche', False)])
    found = bundles.player_bundles(items, prices, anchor, gem, low=40, high=60, discount=0.0, n_bundles=1)
    assert len(found) == 1 and found[0]['widened']          # 90 fits only at 1.5x (90)
    none = bundles.player_bundles(items, prices, anchor, gem, low=10, high=20, discount=0.0, n_bundles=1)
    assert none == []                                       # 90 is more than 2x 20


def test_discount_counts_against_the_budget():
    items, prices, anchor, gem = candidates([(20, 'popular', True), (20, 'mid', False), (20, 'niche', False)])
    assert bundles.player_bundles(items, prices, anchor, gem, 0, 45, 0.25, n_bundles=1)[0]['widened'] is False
    assert bundles.bundle_price(60.0, 0.25) == 45.0


def games_table():
    return pd.DataFrame({
        'item_id': ['p1', 'p2', 'm1', 'm2', 'm3', 'n1', 'free'],
        'list_price': [10.0, 12.0, 5.0, 6.0, 7.0, 8.0, 0.0],
        'popularity_band': ['popular', 'popular', 'mid', 'mid', 'mid', 'niche', 'popular'],
        'can_anchor': [True, True, False, False, False, False, False],
        'can_bundle': [True] * 7,
        'train_players': [5000, 4000, 500, 400, 300, 50, 9000],
        'train_owners': [6000, 5000, 600, 500, 400, 60, 9500],
    })


def test_shared_list_skips_owned_games_and_free_games():
    games = games_table()
    ranked = bundles.shared_candidates(games)
    assert 'free' not in set(ranked['item_id'])
    owned = pd.DataFrame({'user_id': ['u1'], 'item_id': ['p1']})
    budgets = pd.DataFrame({'user_id': ['u1', 'u2'], 'budget_low': [0.0, 0.0], 'budget_high': [100.0, 100.0],
                            'budget_source': ['all_players'] * 2})
    rows = pd.DataFrame(bundles.bundles_from_shared_list(ranked, ['u1', 'u2'], owned, budgets, 'pop', 0.25))
    assert not ((rows['user_id'] == 'u1') & (rows['item_id'] == 'p1')).any()
    first = rows[(rows['user_id'] == 'u2') & (rows['bundle_rank'] == 1)]
    assert first['item_id'].iat[0] == 'p1'                  # the most-played anchor
    assert (first['anchor_item_id'] == 'p1').all()
    assert first['list_total'].iat[0] == pytest.approx(first['list_price'].sum())
    rows['reason_type'] = 'popular'
    assert bundles.check_bundles(rows, owned, games, REASON_TYPES) == []


def test_bundles_from_lists_reads_each_players_ranking():
    games = games_table()
    cands = pd.DataFrame({'user_id': ['u'] * 5, 'rank': [5, 1, 2, 3, 4],
                          'item_id': ['p2', 'n1', 'p1', 'm1', 'm2']}).merge(games, on='item_id')
    budgets = pd.DataFrame({'user_id': ['u'], 'budget_low': [0.0], 'budget_high': [100.0],
                            'budget_source': ['own_library']})
    rows = pd.DataFrame(bundles.bundles_from_lists(cands, budgets, 'als', 0.0))
    assert rows['item_id'].tolist()[:4] == ['p1', 'n1', 'm1', 'm2']


def good_rows():
    return pd.DataFrame({
        'user_id': ['u'] * 3, 'model': ['m'] * 3, 'bundle_rank': [1] * 3, 'position': [1, 2, 3],
        'item_id': ['p1', 'm1', 'n1'], 'list_price': [10.0, 5.0, 8.0], 'list_total': [23.0] * 3,
        'bundle_price': [17.25] * 3, 'anchor_item_id': ['p1'] * 3, 'reason_type': ['similar_players', 'hidden_gem',
                                                                                    'hidden_gem']})


@pytest.mark.parametrize('change, message', [
    (lambda r: r.assign(list_total=30.0), 'list_total'),
    (lambda r: r.assign(bundle_price=40.0), 'bundle_price'),
    (lambda r: r.iloc[:2], 'games'),
    (lambda r: r.assign(position=[1, 2, 4]), 'positions'),
    (lambda r: r.assign(anchor_item_id='m1'), 'anchor_item_id'),
    (lambda r: r.assign(item_id=['m1', 'p1', 'n1'], anchor_item_id='m1'), 'not an anchor'),
    (lambda r: r.assign(reason_type='because'), 'reason_type'),
    (lambda r: r.assign(bundle_rank=2), 'bundle_rank'),
])
def test_check_bundles_finds_problems(change, message):
    games = games_table()
    owned = pd.DataFrame({'user_id': ['x'], 'item_id': ['p1']})
    assert bundles.check_bundles(good_rows(), owned, games, REASON_TYPES) == []
    problems = bundles.check_bundles(change(good_rows()), owned, games, REASON_TYPES)
    assert any(message in p for p in problems), problems


def test_check_bundles_finds_owned_games():
    owned = pd.DataFrame({'user_id': ['u'], 'item_id': ['m1']})
    assert any('owns' in p for p in bundles.check_bundles(good_rows(), owned, games_table(), REASON_TYPES))


def test_summary_counts_lesser_known_games():
    rows = good_rows().assign(discount=0.25, budget_low=10.0, budget_high=20.0, budget_widened=False)
    out = bundles.summary(rows, games_table().set_index('item_id')['popularity_band'], players_total=2)
    assert out['m']['players_share'] == 0.5
    assert out['m']['with_lesser_known'] == 1.0
    assert out['m']['fits_own_budget'] == 1.0
    assert out['m']['lesser_known_share_of_games'] == round(2 / 3, 4)


# --- co-play and genre bonuses -----------------------------------------------------------

GENRES = pd.Series({'g0': ['Action'], 'g1': ['Action'], 'g2': ['Action'], 'g3': ['Action', 'Early Access'],
                    'g4': ['Action', 'RPG'], 'g5': None})
PAIRS = pd.DataFrame({'antecedent_item_id': ['g3', 'other'], 'consequent_item_id': ['g0', 'g0']})


def picks(rule_bonus, genre_bonus, low=0, high=100):
    items, prices, anchor, gem = candidates([(10, 'popular', True)] + [(10, 'mid', False)] * 5)
    compat = bundles.Compatibility(GENRES, PAIRS, ['Early Access'], rule_bonus, genre_bonus)
    found = bundles.player_bundles(items, prices, anchor, gem, low, high, 0.0, n_bundles=1, target_size=3, compat=compat)
    return list(found[0]['positions'])


def test_bonuses_move_up_co_play_partners_and_new_genres():
    assert picks(0, 0) == [0, 1, 2]           # no bonus: the model's order
    assert picks(5, 0) == [0, 3, 1]           # g3 has a rule with the anchor, whichever way the rule points
    assert picks(0, 5) == [0, 4, 1]           # g4 brings RPG; Early Access (g3) is not variety
    assert picks(10, 5) == [0, 3, 4]          # the rule first, then the new genre
    assert picks(1, 0) == [0, 1, 2]           # one place is not enough to pass g1 and g2


def test_bonuses_never_break_the_budget():
    items, prices, anchor, gem = candidates([(10, 'popular', True), (10, 'mid', False), (10, 'mid', False),
                                             (90, 'mid', False)])
    compat = bundles.Compatibility(GENRES, PAIRS, (), 100, 100)
    found = bundles.player_bundles(items, prices, anchor, gem, 0, 40, 0.0, n_bundles=1, compat=compat)
    assert list(found[0]['positions']) == [0, 1, 2] and not found[0]['widened']


def test_zero_bonuses_give_the_plain_builder():
    rng = np.random.default_rng(0)
    n = 60
    items = np.array([f'g{i}' for i in range(n)], dtype=object)
    prices, gem = rng.integers(2, 40, n).astype(float), rng.random(n) < 0.7
    genres = pd.Series({i: ['Action'] for i in items})
    compat = bundles.Compatibility(genres, PAIRS, (), 0, 0)
    for low, high in [(0, 50), (39, 80), (60, 70)]:
        plain = bundles.player_bundles(items, prices, ~gem, gem, low, high, 0.25)
        same = bundles.player_bundles(items, prices, ~gem, gem, low, high, 0.25, compat=compat)
        assert [list(b['positions']) for b in plain] == [list(b['positions']) for b in same]


def test_has_rule_looks_at_every_pair():
    compat = bundles.Compatibility(GENRES, PAIRS)
    assert compat.has_rule(['g1', 'g0', 'g3']) and not compat.has_rule(['g1', 'g2', 'unknown'])
