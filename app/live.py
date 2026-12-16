"""Recommendations and bundles for one Steam account, worked out while the app runs. No Streamlit.

``fetch_library`` reads a public library from the Steam Web API; ``live_account``
turns it into rows of the app's own tables, so every page shows the account like
any other player. The steps are the project's own code: the rating rules
(models/recommend_steam_id.library_ratings), the ALS fold-in and gem boost
(models/als), the bundle rules (models/bundles), the FP-Growth reasons
(models/bundle_rules) and the export's reason sentences.

Nothing is written to disk. Errors never include the request, which holds the key.
"""
import time
import urllib.error
from dataclasses import dataclass, field

from app.live_bundles import Preferences, build_groups

import numpy as np
import pandas as pd

from app.contract import anonymize_user_id, to_frame, validate_table
from app.export import reason_texts, to_arrow
from app.live_model import LiveModel
from steam_2026.fetch_steam_libraries import StopRun, default_opener, fetch_one
from models import als, bundle_rules, bundles, reasons
from models.recommend_steam_id import library_ratings, resolve_steam_id

TOP_K = 20
PRIVATE = ('This profile hides its game details. In Steam, open Profile > Edit Profile > Privacy Settings, set '
           '"Game details" to Public, then try again.')


class LiveError(Exception):
    """A problem to show to the user as it is."""


@dataclass(frozen=True)
class LiveAccount:
    user_id: str     # anonymized, like every player in the app
    tables: dict     # contract table name -> rows for this account
    owned: int       # games in the Steam library
    known: int       # of those, games in the active catalog
    learned: int     # played games the ALS model could learn from

    dataset: str = '2016'
    blend_weight: float = 0.0
    preferences: Preferences = Preferences()
    styles: dict = field(default_factory=dict)
    library_rows: list = field(default_factory=list, repr=False)

    @property
    def message(self) -> str:
        text = f'Loaded {self.owned:,} games; {self.known:,} match the {self.dataset} catalog.'
        if not self.learned:
            return text + ' None of the games played are in the model, so the picks are popularity only.'
        return text + f' The picks are based on {self.learned:,} played games.'


# ---------------------------------------------------------------------------
# Steam

def fetch_library(account: str, key: str, opener=default_opener) -> tuple[str, list]:
    """(Steam ID, games) of a public account given as a 17-digit ID, profile name or profile link."""
    account = account.strip()
    if not account:
        raise LiveError('Enter a Steam ID, profile name or profile link.')
    quick = lambda url: opener(url, timeout=10)
    try:
        steam_id = resolve_steam_id(account, key, quick)
        status, games = fetch_one(steam_id, key, quick, sleep=lambda s: time.sleep(min(s, 2)), max_retries=1)
    except SystemExit:  # resolve_steam_id is a command-line helper
        raise LiveError('No Steam account with that name. Check the spelling, or use the 17-digit Steam ID.') from None
    except StopRun as stop:
        raise LiveError(str(stop)) from None
    except urllib.error.HTTPError as error:
        raise LiveError('Steam refused the key. Check STEAM_API_KEY.' if error.code in (401, 403)
                        else f'Steam answered with an error (HTTP {error.code}). Try again later.') from None
    except (OSError, ValueError):
        raise LiveError('Could not reach Steam. Check the internet connection and try again.') from None
    if status == 'private':
        raise LiveError(PRIVATE)
    if status != 'ok':
        raise LiveError('Steam did not return the library. Check the account and try again.')
    return steam_id, games


# ---------------------------------------------------------------------------
# Recommendations

def _ranked(item_ids, scores=None) -> pd.DataFrame:
    return pd.DataFrame({'item_id': np.asarray(item_ids, dtype=object), 'rank': np.arange(1, len(item_ids) + 1),
                         'score': np.nan if scores is None else np.asarray(scores, dtype=float)})


def player_lists(model: LiveModel, ratings: pd.DataFrame, owned: set, played: int, main_genre: str | None,
                 rankings=None) -> dict:
    """The five lists of models/05_recommendations for one player, `blend_depth` deep (genre: TOP_K).

    ratings: item_id, rating (positive). owned: game groups to skip. played:
    played games, which decide how far the blend trusts ALS. Keys: popularity,
    genre, als, als_gem, blend; the ALS lists are left out without a rated
    game the model knows. Each has item_id, rank, score, reason_type.
    """
    s, depth = model.settings, model.settings['blend_depth']
    games = model.games[model.games['can_recommend']]
    free = games[~games['item_id'].isin(owned)]
    train_players = model.games.set_index('item_id')['train_players']
    lesser_below = s['config']['popularity_band_edges'][1]
    lists = {'popularity': _ranked(free['item_id'].head(depth)).assign(reason_type='popular')}

    in_genre = free['genres_clean'].map(lambda g: main_genre is not None and g is not None and main_genre in list(g))
    genre = _ranked(pd.concat([free.loc[in_genre.astype(bool)], free.loc[~in_genre.astype(bool)]])['item_id'].head(TOP_K))
    lists['genre'] = genre.assign(reason_type=np.where(np.arange(len(genre)) < in_genre.sum(), 'genre_match', 'popular'))

    position = {g: i for i, g in enumerate(model.item_ids)}
    known = [(position[g], r) for g, r in zip(ratings['item_id'], ratings['rating']) if g in position]
    if known:
        vector = als.fold_in(model.item_vecs, [p for p, _ in known], [r for _, r in known],
                             s['als']['reg_param'], s['als']['alpha'])
        allowed = set(games['item_id'])
        cols = np.array([i for i, g in enumerate(model.item_ids) if g in allowed], dtype=np.int64)
        ids = model.item_ids[cols]
        skip = np.flatnonzero(np.isin(ids.astype(str), list(owned))) if owned else np.array([], dtype=np.int64)
        boost = als.gem_multiplier(train_players.reindex(ids).fillna(0), s['gem_strength'], s['gem_k'])
        for name, multiplier in [('als', None), ('als_gem', boost.astype(np.float32))]:
            top, scores = als.score_top_k(vector[None, :], model.item_vecs[cols], len(ids) if rankings is not None else depth,
                                          np.zeros(len(skip), dtype=np.int64), skip, item_multiplier=multiplier)
            keep = top[0] >= 0
            found = _ranked(ids[top[0][keep]], scores[0][keep])
            if rankings is not None:
                rankings[name] = pd.Index(found.item_id)
                found = found.head(depth)
            lists[name] = found.assign(reason_type=reasons.als_reasons(found['item_id'], train_players, lesser_below))

    # models/als.blend_lists for one player
    weight = played / (played + s['blend_k_weight']) if known and played else 0.0
    part = lambda key, w: (w * (1 - (lists[key]['rank'] - 1) / depth)).set_axis(lists[key]['item_id'])
    both = pd.DataFrame({'als_part': part('als_gem', weight) if known else pd.Series(dtype=float),
                         'pop_part': part('popularity', 1 - weight)}).fillna(0.0)
    both = both.rename_axis('item_id').reset_index().assign(score=lambda d: d['als_part'] + d['pop_part'])
    both = both.sort_values(['score', 'item_id'], ascending=[False, True], kind='stable').head(depth)
    lists['blend'] = _ranked(both['item_id'], both['score']).assign(
        reason_type=reasons.blend_reasons(both['item_id'], both['als_part'], both['pop_part'], train_players,
                                          lesser_below))
    if rankings is not None and known:
        rankings['blend_weight'] = weight
        # Keep the exact recommendation prefix. For restrictive budgets, extend
        # it using the same weighted rank formula over the full candidate pool.
        head = lists['blend'].set_index('item_id')['reason_type']
        als_ids = rankings['als_gem']
        pop_ids = pd.Index(free['item_id'])
        full_depth = max(len(als_ids), len(pop_ids), 1)

        def contribution(ids, share):
            return pd.Series(share * (1 - np.arange(len(ids)) / full_depth), index=ids)

        tail = pd.DataFrame({'als_part': contribution(als_ids, weight),
                             'pop_part': contribution(pop_ids, 1 - weight)}).fillna(0.0)
        tail = tail.drop(index=head.index).rename_axis('item_id').reset_index()
        tail['score'] = tail.als_part + tail.pop_part
        tail = tail.sort_values(['score', 'item_id'], ascending=[False, True])
        why = reasons.blend_reasons(tail.item_id, tail.als_part, tail.pop_part, train_players, lesser_below)
        rankings['blend_reasons'] = pd.concat([head, pd.Series(why, index=tail.item_id)])
        rankings['blend'] = rankings['blend_reasons'].index
    return lists


def genre_rows(model: LiveModel, played: pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Genre scores as cleaning/03 user_genre_scores computes them, and the most-played genre.

    played: item_id, rating for every played game in our data.
    """
    config = model.settings['config']
    genres_of = model.games.set_index('item_id')['genres_clean']
    rows = []
    for item, rating in zip(played['item_id'], played['rating']):
        found = genres_of.get(item)
        taste = sorted(set(found if found is not None else ()) - set(config['non_taste_genres']))
        rows += [(g, 1 / len(taste), rating / len(taste)) for g in taste]
    if not rows:
        return pd.DataFrame(columns=['genre', 'played_games', 'exposure_score', 'satisfaction_score']), None
    per = pd.DataFrame(rows, columns=['genre', 'weight', 'like']).groupby('genre').agg(
        played_games=('weight', 'size'), weight=('weight', 'sum'), like=('like', 'sum'))
    out = model.genres.set_index('genre').join(per).fillna({'played_games': 0, 'weight': 0.0, 'like': 0.0})
    k, (low, high) = config['genre_shrinkage'], config['genre_score_clip']
    share = (out['weight'] + k * out['population_share']) / (out['weight'].sum() + k)
    rate = (out['like'] + k * out['population_like_rate']) / (out['weight'] + k)
    out['exposure_score'] = np.log(share / out['population_share']).clip(low, high)
    liked = out['population_like_rate'].where(out['population_like_rate'] > 0)
    out['satisfaction_score'] = np.log(rate / liked).clip(low, high)
    out = out.reset_index()
    main = out[out['played_games'] > 0].sort_values(['weight', 'genre'], ascending=[False, True])['genre']
    return (out[['genre', 'played_games', 'exposure_score', 'satisfaction_score']].astype({'played_games': 'int64'}),
            main.iat[0] if len(main) else None)


# ---------------------------------------------------------------------------
# Bundles

def player_bundles(model: LiveModel, user_id: str, gem_list: pd.DataFrame | None, owned: set,
                   *, rankings=None, excluded=None, main_genre=None, styles=None, preferences=Preferences()) -> pd.DataFrame:
    """models/07_bundles and 08_bundle_rules for one player: bundles from the gem model's list and from popularity."""
    s = model.settings
    info = model.games.set_index('item_id')
    prices = pd.DataFrame({'user_id': user_id, 'list_price': info['list_price'].reindex(list(owned)).to_numpy()})
    low, high = s['default_budget']
    budget = pd.DataFrame([{'user_id': user_id, 'budget_low': low, 'budget_high': high, 'budget_source': 'all_players'}])
    if (prices['list_price'] > 0).sum() >= bundles.MIN_PRICED_GAMES:
        budget = bundles.budget_bands([user_id], prices)
    if rankings is not None:
        rows, labels = build_groups(model, user_id, rankings, owned, excluded, budget.iloc[0], main_genre, preferences)
        styles.update(labels)
    else:
        rows = []
        if gem_list is not None:
            ranked = gem_list[['item_id', 'rank']].join(info[['list_price', 'can_anchor', 'can_bundle', 'popularity_band']],
                                                        on='item_id').assign(user_id=user_id)
            rows += bundles.bundles_from_lists(ranked[ranked['can_bundle'].astype(bool)], budget, s['models']['als_gem'],
                                               s['discount'], compat=model.compatibility)
        mine = pd.DataFrame({'user_id': user_id, 'item_id': sorted(owned)}, dtype=object)
        rows += bundles.bundles_from_shared_list(bundles.shared_candidates(model.games), [user_id], mine, budget,
                                                 s['models']['popularity'], s['discount'],
                                                 compat=model.compatibility)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    chosen = bundle_rules.bundle_rules(out, model.rules, info['popularity_band'])
    return bundle_rules.add_bundle_reasons(out, chosen, info['name'].to_dict())


# ---------------------------------------------------------------------------
# One account as rows of the app's tables

def tier_of(owned: int, played: int, edges) -> str:
    if not owned:
        return 'no_games'
    if not played:
        return 'unplayed_library'
    return 'cold' if played < edges[0] else 'medium' if played < edges[1] else 'warm'


def live_account(model: LiveModel, steam_id: str, steam_games: list) -> LiveAccount:
    """Everything the pages show for one account, from its Steam library (``fetch_library``)."""
    return recommend_library(model, anonymize_user_id(steam_id), steam_games)


def recommend_library(model, user_id, steam_games, preferences=Preferences()):
    """Recompute using session library rows and an already anonymized ID."""
    s = model.settings
    raw = pd.DataFrame(steam_games, columns=['item_id', 'item_name', 'playtime_forever']).astype({'item_id': str})
    library_rows = raw.to_dict('records') if s.get('dataset') == '2026' else []
    raw = raw.merge(model.catalog, on='item_id', how='left')
    known = raw.dropna(subset=['game_group_id'])
    library = known.groupby('game_group_id', as_index=False)['playtime_forever'].sum().rename(
        columns={'game_group_id': 'item_id', 'playtime_forever': 'playtime_min'})
    owned = set(library['item_id'])
    modern = s.get('dataset') == '2026'
    ratings = library_ratings(library, model.signals, s['als'].get('option', 'preference_weight'), s['config'])
    genres, main_genre = genre_rows(model, ratings)
    learned = int(ratings['item_id'].isin(set(model.item_ids)).sum())

    rankings = {} if modern else None
    styles = {}
    excluded = preferences.excluded(model.games) if modern else set()
    lists = player_lists(model, ratings, owned | excluded, learned if modern else len(ratings), main_genre, rankings)

    # --- recommendations and bundles, with reasons
    liked = ratings[['item_id']].assign(user_id=user_id)
    names = model.games.set_index('item_id')['name']
    genre_of = pd.Series({user_id: main_genre})

    def explain(frame):
        frame = frame.assign(because_item_id=None)
        needs = frame['reason_type'].isin(['similar_players', 'hidden_gem'])
        if needs.any():
            frame.loc[needs, 'because_item_id'] = reasons.because_items(
                model.item_ids, model.item_vecs, frame.loc[needs, ['user_id', 'item_id']], liked)
        return frame.assign(reason_text=reason_texts(frame, names, genre_of))

    recs = explain(pd.concat([f.head(TOP_K).assign(model=s['models'][key], user_id=user_id)
                              for key, f in lists.items()], ignore_index=True))
    bundle_rows = player_bundles(model, user_id, lists.get('als_gem'), owned, rankings=rankings,
                                 excluded=excluded, main_genre=main_genre, styles=styles, preferences=preferences)
    if len(bundle_rows):
        is_gem = bundle_rows['model'] == s['models']['als_gem']
        kinds = reasons.als_reasons(bundle_rows['item_id'], model.games.set_index('item_id')['train_players'],
                                    s['config']['popularity_band_edges'][1])
        bundle_rows['reason_type'] = np.where(is_gem, kinds, 'popular')
        if modern and 'blend' in rankings:
            blended = bundle_rows.model == s['models']['blend']
            bundle_rows.loc[blended, 'reason_type'] = bundle_rows.loc[blended, 'item_id'].map(
                rankings['blend_reasons'])
        bundle_rows = explain(bundle_rows)

    # --- library and profile: every Steam game, also the ones our data does not know
    new = raw[raw['game_group_id'].isna()].drop_duplicates('item_id')
    minutes = pd.concat([library, new[['item_id', 'playtime_forever']].rename(
        columns={'playtime_forever': 'playtime_min'})], ignore_index=True)
    label = dict(zip(ratings['item_id'], np.where(ratings['rating'] > s['config']['preference_weights'][
        'played_low_evidence'], 'inferred_like', 'unknown')))
    if modern:
        # Log hours are confidence weights, not a binary preference label.
        label = {}
    shelf = minutes.assign(user_id=user_id, play_status=np.where(minutes['playtime_min'] > 0, 'played', 'unplayed'),
                           preference_label=minutes['item_id'].map(label).astype('string').fillna('unknown'))
    n_played = int((minutes['playtime_min'] > 0).sum())
    profile = pd.DataFrame([{
        'user_id': user_id, 'user_tier': tier_of(len(minutes), n_played, s['config']['user_tier_edges']),
        'library_owned_games': len(minutes), 'library_played_games': n_played,
        'library_unplayed_games': len(minutes) - n_played,
        'backlog_share': (len(minutes) - n_played) / len(minutes) if len(minutes) else None, 'eval_group': None}])
    unknown_games = pd.DataFrame([{
        'item_id': i, 'name': n or None, 'genres_clean': [], 'tags': [], 'list_price': None, 'can_price': False,
        'is_free': None, 'can_recommend': False, 'can_bundle': False, 'train_players': 0, 'popularity_band': 'niche',
        'can_anchor': False} for i, n in zip(new['item_id'], new['item_name'])])

    tables = {}
    if modern:
        visible = owned | set(recs.item_id) | set(bundle_rows.get('item_id', []))
        known_games = model.games[model.games.item_id.isin(visible)]
        unknown_games = pd.concat([known_games, unknown_games], ignore_index=True)
        labels = {'popularity': 'Popular', 'genre': 'Popular in your genre', 'als': 'ALS',
                  'als_gem': 'ALS + discovery', 'blend': 'Blend'}
        tables['models'] = pd.DataFrame([
            dict(model=s['models'][key], label=label, is_default=key == 'blend', position=i)
            for i, (key, label) in enumerate(labels.items(), 1)])
    for name, frame in {'player_profile': profile, 'player_library': shelf, 'player_genres': genres.assign(user_id=user_id),
                        'recommendations': recs, 'bundles': bundle_rows, 'games': unknown_games}.items():
        table = to_arrow(name, frame)
        problems = validate_table(name, table)
        if problems:
            raise ValueError(f'Live {name} rows break the data contract: {problems}')
        tables[name] = to_frame(table)
        if modern and name == 'games':
            years = known_games.set_index('item_id').release.dt.year
            tables[name]['release_year'] = tables[name].item_id.map(years).astype('Int64')
    return LiveAccount(user_id, tables, owned=len(minutes), known=len(library), learned=learned,
                       dataset=s.get('dataset', '2016'), preferences=preferences, styles=styles,
                       library_rows=library_rows, blend_weight=rankings.get('blend_weight', 0.0) if modern else 0.0)
