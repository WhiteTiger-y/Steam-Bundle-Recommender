import datetime as dt

import pytest
from pyspark.sql import functions as F

from cleaning import game_rules
from conftest import ROOT, load_notebook_module

games = load_notebook_module('cleaning/02_game_cleaning.py', 'game_cleaning')

STORE = ('item_id string, name string, genres array<string>, tags array<string>, specs array<string>, '
         'developer string, publisher string, release_date_raw string, release_date date, '
         'release_date_precision string, price_raw string, price_numeric double, is_free boolean, '
         'metadata_conflict boolean')
OWNED = 'item_id string, owners long, players long, library_name string, owner_set_hash string'
OVERRIDES = 'item_id string, override_role string'


@pytest.mark.parametrize('name, role', [
    ('Dota 2 Test', 'test_or_beta'), ('Left 4 Dead 2 Beta', 'test_or_beta'), ('Starbound - Unstable', 'test_or_beta'),
    ('Killing Floor 2 - SDK', 'tool'), ('Black Mesa Dedicated Server', 'tool'), ('Spintires Editor', 'tool'),
    ('Curvatron - Soundtrack', 'dlc'), ('Serious Sam 3 Bonus Content', 'dlc'),
    ('PAYDAY: The Web Series: Hector', 'media'), ('CS:GO Player Profiles: device - Team SoloMid', 'media'),
    ('Test Drive Unlimited 2', None), ('Ostfront', None), ('The Elder Scrolls V: Skyrim', None),
    ('Demolition Company', None), ('Lost Planet', None),
    ('DLC Quest', 'dlc'),   # a rule mistake: corrected by app ID in item_role_overrides.csv
])
def test_name_rule(name, role):
    assert game_rules.name_role(name) == role


def test_reviewed_tables_are_valid(spark):
    same_game, overrides = games.read_reference(spark)
    assert same_game.count() > 0 and overrides.count() > 0
    pairs = {r.item_id: r.override_role for r in overrides.collect()}
    assert pairs['230050'] == 'game' and pairs['362280'] == 'media' and pairs['425681'] == 'software'
    labels = {}
    for r in same_game.collect():
        labels.setdefault(r.same_game, set()).add(r.item_id)
    assert labels['cod_black_ops_2'] == {'202970', '202990', '212910'}
    # Different games that are only handed out together must not be listed as one game.
    listed = set().union(*labels.values())
    for different in ['21090', '21110', '12170', '12180', '200960', '200980', '233510', '233530']:
        assert different not in listed


def test_reviewed_tables_reject_bad_rows(spark, tmp_path):
    (tmp_path / 'same_game_app_ids.csv').write_text('same_game,app_id,name,reason\nx,1,A,r\n')
    (tmp_path / 'item_role_overrides.csv').write_text('app_id,role,name,reason\n')
    with pytest.raises(ValueError, match='at least two'):
        games.read_reference(spark, tmp_path)
    (tmp_path / 'same_game_app_ids.csv').write_text('same_game,app_id,name,reason\n')
    (tmp_path / 'item_role_overrides.csv').write_text('app_id,role,name,reason\n5,toy,A,r\n')
    with pytest.raises(ValueError, match='role'):
        games.read_reference(spark, tmp_path)


def store_row(item, name, genres=(), tags=(), specs=(), release=None, raw=None, price=None, free=None):
    date = dt.date.fromisoformat(release) if release else None
    return (item, name, list(genres), list(tags), list(specs), None, None, raw or release, date, None,
            repr(price), price, free, False)


def test_catalog_roles_window_price_and_genres(spark, config):
    store = spark.createDataFrame([
        store_row('10', 'Old Game', ['Action'], release='2012-01-01', price=9.99),
        store_row('20', 'Aseprite', ['Design & Illustration'], release='2014-01-01', price=14.99),
        store_row('30', 'Some DLC', ['Action'], specs=['Downloadable Content'], release='2014-01-01'),
        store_row('40', 'New Game', ['RPG'], release='2017-03-01', price=19.99),
        store_row('50', 'Free Game', [], tags=['Action', 'Cute'], release='2015-01-01', free=True),
        store_row('60', 'Re-release', ['Adventure'], release='1990-01-01'),
        store_row('70', 'Announced', ['Indie'], raw='Coming Soon'),
        store_row('80', 'Owned Late', ['Action'], release='2017-06-01'),
    ], STORE)
    owned = spark.createDataFrame([('80', 5, 4, 'Owned Late', 'h80'), ('90', 100, 90, 'Skyrim', 'h90'),
                                   ('91', 100, 5, 'Skyrim Test', 'h91'), ('92', 100, 90, 'DLC Quest', 'h92'),
                                   ('93', 100, 9, 'A Web Show: Ep 1', 'h93')], OWNED)
    overrides = spark.createDataFrame([('92', 'game'), ('93', 'media')], OVERRIDES)
    catalog = {r.item_id: r for r in games.item_catalog(store, owned, config, 55, overrides).collect()}
    assert catalog['20'].role == 'software' and catalog['30'].role == 'dlc' and catalog['91'].role == 'test_or_beta'
    assert catalog['20'].role_confidence == 'store_flag' and catalog['91'].role_confidence == 'name_rule'
    assert catalog['92'].role == 'game' and catalog['92'].role_confidence == 'reviewed_override'
    assert catalog['93'].role == 'media' and not catalog['93'].is_game
    # No store metadata: kept as a game, but flagged for review.
    assert catalog['90'].is_game and catalog['90'].needs_review and catalog['90'].name == 'Skyrim'
    assert catalog['10'].role_confidence == 'store_metadata' and not catalog['10'].needs_review
    assert catalog['10'].in_snapshot_window and catalog['50'].in_snapshot_window
    assert catalog['40'].snapshot_window_reason == 'released_after_snapshot'
    assert catalog['60'].snapshot_window_reason == 'app_id_after_cutoff'   # an old date, but a new app ID
    assert catalog['80'].in_snapshot_window and catalog['80'].owned_after_snapshot
    assert not catalog['10'].owned_after_snapshot and not catalog['40'].owned_after_snapshot
    assert catalog['50'].list_price == 0.0 and catalog['50'].can_price
    assert catalog['30'].list_price is None and not catalog['30'].can_price
    assert catalog['50'].genres_clean == ['Action'] and catalog['50'].genres_from_tags
    assert catalog['10'].genres_clean == ['Action'] and not catalog['10'].genres_from_tags


def test_text_release_date_is_outside_the_window(spark, config):
    store = spark.createDataFrame([store_row('5', 'Announced', ['Indie'], raw='Coming Soon')], STORE)
    owned = spark.createDataFrame([], OWNED)
    row = games.item_catalog(store, owned, config, 100, spark.createDataFrame([], OVERRIDES)).first()
    assert row.snapshot_window_reason == 'release_date_is_text' and not row.in_snapshot_window


CATALOG = 'item_id string, name string, is_game boolean, owners long, players long, owner_set_hash string, metadata_available boolean'


def test_only_reviewed_app_ids_merge_and_packages_stay_separate(spark, config):
    catalog = spark.createDataFrame([
        ('202970', 'Black Ops II', True, 100, 80, 'h1', True),
        ('202990', 'Black Ops II - Multiplayer', True, 100, 95, 'h1', False),
        ('212910', 'Black Ops II - Zombies', True, 100, 90, 'h1', False),
        ('21090', 'F.E.A.R.', True, 100, 90, 'h2', True),                  # one package, three games
        ('21110', 'F.E.A.R.: Extraction Point', True, 100, 30, 'h2', True),
        ('21120', 'F.E.A.R.: Perseus Mandate', True, 100, 20, 'h2', True),
        ('550', 'Left 4 Dead 2', True, 100, 99, 'h3', True),
        ('223530', 'Left 4 Dead 2 Beta', False, 100, 5, 'h3', False),      # not a game: never grouped
        ('1', 'Small A', True, 10, 10, 'h4', True),                         # below twin_min_owners
        ('2', 'Small B', True, 10, 10, 'h4', True),
        ('3', 'Store only', True, 0, 0, None, True),
    ], CATALOG)
    same_game = spark.createDataFrame([('202970', 'bo2'), ('202990', 'bo2'), ('212910', 'bo2')],
                                      'item_id string, same_game string')
    result = {r.item_id: r for r in games.assign_game_groups(catalog, same_game, {**config, 'twin_min_owners': 50}).collect()}
    # Listed as one game: the member with store metadata is canonical, even with fewer players.
    assert {result[i].game_group_id for i in ['202970', '202990', '212910']} == {'202970'}
    assert result['202970'].is_group_canonical and result['202970'].group_size == 3
    assert result['202970'].co_owned_set_id is None   # identical owners, but all one game
    # Owned together but not listed: separate games in one co-owned set.
    assert [result[i].game_group_id for i in ['21090', '21110', '21120']] == ['21090', '21110', '21120']
    assert {result[i].co_owned_set_id for i in ['21090', '21110', '21120']} == {'21090'}
    assert result['223530'].game_group_id == '223530' and result['223530'].co_owned_set_id is None
    assert result['550'].co_owned_set_id is None
    assert result['1'].co_owned_set_id is None and result['3'].game_group_id == '3'


def test_game_groups_count_each_player_once_and_mark_bundle_games(spark):
    rows = [
        ('1', 'Game', True, True, '1', True, True, 0.0, True, False, ['Action'], None),
        ('2', 'Game MP', True, False, '1', False, True, None, False, None, [], None),
        ('3', 'Game Test', False, False, '3', True, True, None, False, None, [], None),
        ('4', 'Unpriced', True, True, '4', True, True, None, False, None, ['RPG'], '4'),
    ]
    catalog = (spark.createDataFrame(rows, 'item_id string, name string, is_game boolean, metadata_available boolean, '
                                     'game_group_id string, is_group_canonical boolean, in_snapshot_window boolean, '
                                     'list_price double, can_price boolean, is_free boolean, '
                                     'genres_clean array<string>, co_owned_set_id string')
               .withColumn('name_source', F.lit('store')).withColumn('role_confidence', F.lit('store_metadata'))
               .withColumn('needs_review', F.lit(False)).withColumn('owned_after_snapshot', F.lit(False))
               .withColumn('genres_from_tags', F.lit(False)).withColumn('tags', F.array().cast('array<string>'))
               .withColumn('specs', F.array().cast('array<string>')).withColumn('developer', F.lit(None).cast('string'))
               .withColumn('publisher', F.lit(None).cast('string')).withColumn('release_date', F.lit(None).cast('date'))
               .withColumn('release_date_precision', F.lit(None).cast('string')))
    interactions = spark.createDataFrame([('u', '1', 0), ('u', '2', 30), ('v', '1', 0), ('w', '3', 10)],
                                         'user_id string, item_id string, playtime_min long')
    result = {r.game_group_id: r for r in games.game_groups(catalog, interactions).collect()}
    assert set(result) == {'1', '4'}
    assert result['1'].owners == 2 and result['1'].players == 1 and result['1'].member_item_ids == ['1', '2']
    assert result['1'].can_recommend and result['1'].can_bundle and result['1'].list_price == 0.0
    assert result['4'].can_recommend and not result['4'].can_bundle and result['4'].co_owned_set_id == '4'


def test_reviewed_ids_missing_from_a_sample_are_reported_not_fatal(spark, config):
    catalog = spark.createDataFrame(
        [('1', 'game', True, '1', True, 1, None, 10, 'h1')],
        'item_id string, role string, is_game boolean, game_group_id string, is_group_canonical boolean, '
        'group_size int, co_owned_set_id string, owners long, owner_set_hash string')
    groups = spark.createDataFrame([('1', True, True, True, True, 9.99)],
                                   'game_group_id string, can_recommend boolean, in_snapshot_window boolean, '
                                   'can_bundle boolean, can_price boolean, list_price double')
    interactions = spark.createDataFrame([('u', '1')], 'user_id string, item_id string')
    same_game = spark.createDataFrame([], 'item_id string, same_game string')
    overrides = spark.createDataFrame([('1', 'game'), ('362180', 'media')], OVERRIDES)   # 362180: only in libraries
    absent = games.validate_games(catalog, groups, interactions, same_game, overrides, {**config, 'mode': 'sample'})
    assert absent == {'item_role_overrides.csv': ['362180']}
    with pytest.raises(AssertionError, match='not in the catalog'):
        games.validate_games(catalog, groups, interactions, same_game, overrides, {**config, 'mode': 'full'})
