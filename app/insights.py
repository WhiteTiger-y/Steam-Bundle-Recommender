"""Tables and charts for the Insights page: player groups, co-play patterns and pipeline run times. No Streamlit."""
import altair as alt
import pandas as pd

from app.charts import BLUE, TEXT

STAGE_LABELS = {
    'cleaning/01_load_sources': 'Load raw files', 'cleaning/02_game_cleaning': 'Clean games',
    'cleaning/03_user_cleaning': 'Clean players and split', 'evaluation/01_popularity_baselines': 'Popularity baselines',
    'models/01_als': 'Train and compare ALS', 'models/02_als_cold_start': 'New-player test',
    'models/03_gem_boost': 'Tune gem boost', 'models/04_blend': 'Tune blend',
    'models/05_recommendations': 'Recommendations for every player', 'models/07_bundles': 'Build bundles',
    'models/08_bundle_rules': 'Bundle reasons', 'models/09_player_segments': 'Player groups',
    'models/10_beyond_accuracy': 'Diversity and exposure',
}


def duration(seconds: float) -> str:
    minutes, rest = divmod(int(round(seconds)), 60)
    return f'{minutes}m {rest:02d}s' if minutes else f'{rest}s'


def bars(table: pd.DataFrame, label: str, value: str, text: str) -> alt.LayerChart:
    """One horizontal bar per row in the given order, with the `text` column at its end."""
    top = max(float(table[value].max()), 1e-9)
    base = alt.Chart(table).encode(
        x=alt.X(f'{value}:Q', title=None, axis=None, scale=alt.Scale(domain=[0, top * 1.3])),
        y=alt.Y(f'{label}:N', sort=table[label].tolist(), title=None,
                axis=alt.Axis(labelColor=TEXT, labelLimit=300, ticks=False, domain=False)),
        tooltip=[alt.Tooltip(f'{label}:N'), alt.Tooltip(f'{text}:N', title=value)])
    return (base.mark_bar(color=BLUE, size=20, cornerRadiusEnd=4)
            + base.mark_text(align='left', dx=6, color=TEXT).encode(text=f'{text}:N')
            ).properties(background='transparent', height=34 * max(len(table), 1))


# ---------------------------------------------------------------------------
# Player groups

def group_table(segments: pd.DataFrame) -> pd.DataFrame:
    share = segments['players'] / segments['players'].sum()
    return pd.DataFrame({
        'Group': segments['segment_name'], 'Players': segments['players'], 'Share': share,
        'Games owned': segments['library_games'], 'Hours played': segments['hours'],
        'Never played': segments['backlog_share'], 'In top game': segments['top_game_share'],
        'Plays more': [', '.join(g) if len(g) else '–' for g in segments['top_genres']],
        'label': [f'{s:.1%} · {n:,}' for s, n in zip(share, segments['players'])]})


def group_name(player_segments, segments, user_id: str) -> str | None:
    if player_segments is None or segments is None:
        return None
    mine = player_segments.loc[player_segments['user_id'] == user_id, 'segment']
    if mine.empty:
        return None
    return segments.set_index('segment')['segment_name'].get(mine.iat[0])


# ---------------------------------------------------------------------------
# Co-play patterns

def pattern_table(rules: pd.DataFrame, games: pd.DataFrame, game: str | None = None, lesser_known: bool = False,
                  min_support: float = 0.0, limit: int = 25) -> pd.DataFrame:
    """The strongest rules by lift, one row per pair (the direction with the higher confidence).

    game: only rules that start from this item_id. lesser_known: the second game
    is outside the popular band. min_support: share of player lists with both.
    """
    info = games.drop_duplicates('item_id').set_index('item_id')
    rows = rules[rules['support'] >= min_support]
    if game is not None:
        rows = rows[rows['antecedent_item_id'] == game]
    if lesser_known:
        rows = rows[rows['consequent_item_id'].map(info['popularity_band']) != 'popular']
    rows = rows.sort_values(['lift', 'confidence', 'antecedent_item_id', 'consequent_item_id'],
                            ascending=[False, False, True, True])
    pair = [tuple(sorted(p)) for p in zip(rows['antecedent_item_id'], rows['consequent_item_id'])]
    rows = rows[~pd.Series(pair, index=rows.index, dtype=object).duplicated()].head(limit)
    names = info['name']
    return pd.DataFrame({
        'Players of': rows['antecedent_item_id'].map(names), 'Also play': rows['consequent_item_id'].map(names),
        'Times as likely': rows['lift'], 'Share who do': rows['confidence'], 'Seen in': rows['support'],
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Run times

def runtime_table(runtimes: pd.DataFrame) -> pd.DataFrame:
    rows = runtimes.sort_values('position')
    return pd.DataFrame({'Stage': [STAGE_LABELS.get(s, s) for s in rows['stage']], 'Source': rows['stage'],
                         'Seconds': rows['seconds'], 'Time': [duration(s) for s in rows['seconds']],
                         'Share': rows['seconds'] / rows['seconds'].sum()}).reset_index(drop=True)
