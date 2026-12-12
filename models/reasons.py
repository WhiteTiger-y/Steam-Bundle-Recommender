"""Why each game is recommended: a reason label and, for ALS picks, the player's game it resembles.

Used by models/05_recommendations to write the lists the app shows. All pandas;
no Spark.

reason_type (the app's contract values):
- popular          a most-played game (popularity lists; the popularity part of a blend)
- genre_match      a top game of the player's most-played genre
- similar_players  ALS: players with a similar library play it
- hidden_gem       an ALS pick outside the popular band (fewer than `lesser_below` training players)

because_item_id: for similar_players and hidden_gem picks, the game the player
liked in training whose ALS taste vector is closest (cosine) to the pick. The app
turns it into "Because you played X". None for the other reasons, and when the
player has no liked game ALS knows.
"""
import numpy as np
import pandas as pd

REASON_TYPES = ('similar_players', 'genre_match', 'popular', 'hidden_gem')


def als_reasons(item_ids, train_players, lesser_below):
    """similar_players, or hidden_gem when the game has fewer than `lesser_below` training players."""
    players = pd.Series(item_ids).map(train_players).fillna(0).to_numpy()
    return np.where(players < lesser_below, 'hidden_gem', 'similar_players')


def blend_reasons(item_ids, als_part, pop_part, train_players, lesser_below):
    """The bigger contribution decides: popular, or the ALS reason (ties go to ALS)."""
    from_als = np.asarray(als_part, dtype=float) >= np.asarray(pop_part, dtype=float)
    from_als &= np.asarray(als_part, dtype=float) > 0
    return np.where(from_als, als_reasons(item_ids, train_players, lesser_below), 'popular')


def genre_reasons(item_genres, main_genre):
    """genre_match when the game carries the player's main genre, otherwise popular (the overall fallback)."""
    hits = [g is not None and m is not None and m in list(g) for g, m in zip(item_genres, main_genre)]
    return np.where(hits, 'genre_match', 'popular')


def because_items(item_ids, item_vecs, picks, liked):
    """The liked game closest to each pick, by cosine of ALS item vectors.

    item_ids, item_vecs: the model's games and their factors.
    picks: pandas user_id, item_id (one row per pick that needs a reason).
    liked: pandas user_id, item_id (games each player liked in training).
    Returns an object array aligned with `picks` (None when there is nothing to point to).
    A pick never points to itself.
    """
    vecs = np.asarray(item_vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.where(norms == 0, 1.0, norms)
    pos = pd.Series(np.arange(len(item_ids)), index=pd.Index([str(i) for i in item_ids], dtype=object))
    out = np.full(len(picks), None, dtype=object)
    if not len(picks):
        return out
    picks = picks.reset_index(drop=True)
    pick_rows = picks['item_id'].astype(str).map(pos).to_numpy()
    liked = liked.assign(_row=liked['item_id'].astype(str).map(pos)).dropna(subset=['_row']).reset_index(drop=True)
    all_rows, all_ids = liked['_row'].to_numpy(np.int64), liked['item_id'].astype(str).to_numpy(dtype=object)
    liked_index = liked.groupby('user_id').indices
    for user, index in picks.groupby('user_id').indices.items():
        if user not in liked_index:
            continue
        rows, ids = all_rows[liked_index[user]], all_ids[liked_index[user]]
        rec = pick_rows[index]
        known = ~pd.isna(rec)
        if not known.any():
            continue
        rec_rows = rec[known].astype(np.int64)
        sims = unit[rec_rows] @ unit[rows].T
        sims[rec_rows[:, None] == rows[None, :]] = -np.inf
        best = sims.argmax(axis=1)
        found = np.isfinite(sims[np.arange(len(best)), best])
        chosen = np.where(found, ids[best], None)
        out[index[known]] = chosen
    return out


def check_lists(recs, owned, recommendable, k):
    """Problems with exported lists (an empty list when they are fine).

    recs: user_id, model, rank, item_id, reason_type. owned: user_id, item_id (whole libraries).
    recommendable: set of item_ids the app may show.
    """
    problems = []
    if recs.duplicated(['user_id', 'model', 'rank']).any():
        problems.append('a rank appears twice in one list')
    if recs.duplicated(['user_id', 'model', 'item_id']).any():
        problems.append('a game appears twice in one list')
    stats = recs.groupby(['user_id', 'model'])['rank'].agg(['max', 'count', 'min'])
    if ((stats['max'] != stats['count']) | (stats['min'] != 1)).any():
        problems.append('ranks are not 1..n without gaps')
    if (stats['count'] > k).any():
        problems.append(f'a list is longer than {k}')
    if (~recs['item_id'].isin(recommendable)).any():
        problems.append('a game that cannot be recommended')
    if (~recs['reason_type'].isin(REASON_TYPES)).any():
        problems.append('an unknown reason_type')
    clash = recs[['user_id', 'item_id']].merge(owned[['user_id', 'item_id']].drop_duplicates(), how='inner')
    if len(clash):
        problems.append(f'{len(clash)} recommended games the player already owns')
    return problems
