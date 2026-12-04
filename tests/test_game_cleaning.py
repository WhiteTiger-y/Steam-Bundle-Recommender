import datetime as dt

import pytest
from pyspark.sql import functions as F

from cleaning import game_rules
from conftest import load_notebook_module

games = load_notebook_module('cleaning/02_game_cleaning.py', 'game_cleaning')

STORE = ('item_id string, name string, genres array<string>, tags array<string>, specs array<string>, '
         'developer string, publisher string, release_date_raw string, release_date date, '
         'release_date_precision string, price_raw string, price_numeric double, is_free boolean, '
         'metadata_conflict boolean')
OWNED = 'item_id string, owners long, players long, library_name string, owner_set_hash string'


@pytest.mark.parametrize('name, role', [
    ('Dota 2 Test', 'test_or_beta'), ('Left 4 Dead 2 Beta', 'test_or_beta'), ('Starbound - Unstable', 'test_or_beta'),
    ('Killing Floor 2 - SDK', 'tool'), ('Black Mesa Dedicated Server', 'tool'), ('Spintires Editor', 'tool'),
    ('Curvatron - Soundtrack', 'dlc'), ('Serious Sam 3 Bonus Content', 'dlc'),
    ('PAYDAY: The Web Series: Hector', 'media'), ('CS:GO Player Profiles: device - Team SoloMid', 'media'),
    ('Test Drive Unlimited 2', None), ('Ostfront', None), ('The Elder Scrolls V: Skyrim', None),
    ('Demolition Company', None), ('Lost Planet', None), ('DLC Quest', None),
    ("Unreal Tournament 2004: Editor's Choice Edition", None), ('Aperture Tag: The Paint Gun Testing Initiative', None),
])
def test_name_rule(name, role):
    assert game_rules.name_role(name) == role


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
                                   ('91', 100, 5, 'Skyrim Test', 'h91'), ('92', 100, 90, 'DLC Quest', 'h92')], OWNED)
    catalog = {r.item_id: r for r in games.item_catalog(store, owned, config, app_id_cutoff=55).collect()}
    assert catalog['20'].role == 'software' and catalog['30'].role == 'dlc' and catalog['91'].role == 'test_or_beta'
    assert catalog['92'].role == 'game' and catalog['92'].role_reason == 'none'
    assert catalog['90'].is_game and not catalog['90'].metadata_available and catalog['90'].name == 'Skyrim'
    assert catalog['10'].in_snapshot_window and catalog['50'].in_snapshot_window
    assert catalog['40'].snapshot_window_reason == 'released_after_snapshot'
    assert catalog['60'].snapshot_window_reason == 'app_id_after_cutoff'   # an old date, but a new app ID
    assert catalog['70'].snapshot_window_reason == 'app_id_after_cutoff'
    assert catalog['80'].in_snapshot_window                               # owned, so it existed
    assert catalog['50'].list_price == 0.0 and catalog['50'].can_price
    assert catalog['30'].list_price is None and not catalog['30'].can_price
    assert catalog['50'].genres_clean == ['Action'] and catalog['50'].genres_from_tags
    assert catalog['10'].genres_clean == ['Action'] and not catalog['10'].genres_from_tags


def test_text_release_date_is_outside_the_window(spark, config):
    store = spark.createDataFrame([store_row('5', 'Announced', ['Indie'], raw='Coming Soon')], STORE)
    owned = spark.createDataFrame([], OWNED)
    row = games.item_catalog(store, owned, config, app_id_cutoff=100).first()
    assert row.snapshot_window_reason == 'release_date_is_text' and not row.in_snapshot_window


CATALOG = 'item_id string, name string, is_game boolean, owners long, players long, owner_set_hash string, metadata_available boolean'


def test_identical_owner_sets_merge_games_only(spark, config):
    catalog = spark.createDataFrame([
        ('202970', 'Black Ops II', True, 100, 80, 'h1', True),
        ('202990', 'Black Ops II - Multiplayer', True, 100, 95, 'h1', False),
        ('212910', 'Black Ops II - Zombies', True, 100, 90, 'h1', False),
        ('550', 'Left 4 Dead 2', True, 100, 99, 'h2', True),
        ('223530', 'Left 4 Dead 2 Beta', False, 100, 5, 'h2', False),   # not a game: never merged
        ('1', 'Small A', True, 10, 10, 'h3', True),                       # below twin_min_owners
        ('2', 'Small B', True, 10, 10, 'h3', True),
        ('3', 'Store only', True, 0, 0, None, True),
    ], CATALOG)
    result = {r.item_id: r for r in games.assign_game_groups(catalog, {**config, 'twin_min_owners': 50}).collect()}
    # The member with store metadata is canonical, even though another member has more players.
    assert {result[i].game_group_id for i in ['202970', '202990', '212910']} == {'202970'}
    assert result['202970'].is_group_canonical and result['202970'].group_size == 3
    assert result['223530'].game_group_id == '223530' and result['550'].group_size == 1
    assert result['1'].game_group_id == '1' and result['2'].game_group_id == '2'
    assert result['3'].game_group_id == '3'


def test_game_groups_count_each_player_once(spark):
    catalog = spark.createDataFrame([
        ('1', 'Game', True, True, '1', True, True, 0.0, True, False, ['Action'], False, [], [], None, None, 'day', None),
        ('2', 'Game MP', True, False, '1', False, True, None, False, None, [], False, [], [], None, None, None, None),
        ('3', 'Game Test', False, False, '3', True, True, None, False, None, [], False, [], [], None, None, None, None),
    ], 'item_id string, name string, is_game boolean, metadata_available boolean, game_group_id string, '
       'is_group_canonical boolean, in_snapshot_window boolean, list_price double, can_price boolean, is_free boolean, '
       'genres_clean array<string>, genres_from_tags boolean, tags array<string>, specs array<string>, '
       'developer string, publisher string, release_date_precision string, release_date date')
    name_source = catalog.withColumn('name_source', F.lit('store'))
    interactions = spark.createDataFrame([('u', '1', 0), ('u', '2', 30), ('v', '1', 0), ('w', '3', 10)],
                                         'user_id string, item_id string, playtime_min long')
    rows = {r.game_group_id: r for r in games.game_groups(name_source, interactions).collect()}
    assert set(rows) == {'1'}
    assert rows['1'].owners == 2 and rows['1'].players == 1 and rows['1'].member_item_ids == ['1', '2']
    assert rows['1'].can_recommend and rows['1'].list_price == 0.0
