"""Altair charts for the Library and Comparison pages. One color per chart: bars and points differ by label."""
import math

import altair as alt
import pandas as pd

from app.contract import GENRE_SCORE_RANGE

BLUE = '#4a9fd4'      # on the app's dark background (.streamlit/config.toml)
TEXT = '#dfe6ed'
MUTED = '#8f98a0'
GRID = '#2a3f54'


def model_bars(table: pd.DataFrame, measure: str, compact: bool = False) -> alt.LayerChart:
    """One horizontal bar per model for a share column of comparison.headline_table, with the value at its end."""
    top = table[measure].max()
    x = alt.X(f'{measure}:Q', title=None, axis=None,
              scale=alt.Scale(domain=[0, top * 1.25 if pd.notna(top) and top > 0 else 1]))
    y = alt.Y('Model:N', sort=table['Model'].tolist(), title=None,
              axis=alt.Axis(labelColor=TEXT, labelLimit=150, ticks=False, domain=False))
    tooltip = [alt.Tooltip('Model:N'), alt.Tooltip(f'{measure}:Q', format='.1%')]
    base = alt.Chart(table).encode(x=x, y=y, tooltip=tooltip)
    bars = base.mark_bar(color=BLUE, size=16 if compact else 22, cornerRadiusEnd=4)
    values = base.mark_text(align='left', dx=6, color=TEXT).encode(text=alt.Text(f'{measure}:Q', format='.1%'))
    return (bars + values).properties(background='transparent', height=(30 if compact else 38) * max(len(table), 1))


def trade_off(table: pd.DataFrame) -> alt.LayerChart:
    """Accuracy (x) against discovery (y), one labelled point per model."""
    def axis(title):
        return alt.Axis(format='.0%', title=title, titleColor=TEXT, labelColor=MUTED, gridColor=GRID, tickCount=6)

    low, high = table['Hit rate'].min(), table['Hit rate'].max()
    pad = max((high - low) * 0.2, 0.01)
    base = alt.Chart(table).encode(
        x=alt.X('Hit rate:Q', axis=axis('Accuracy: hit rate, all hidden games'),
                scale=alt.Scale(domain=[max(low - pad, 0), high + pad], nice=False)),
        y=alt.Y('Less popular hit rate:Q', axis=axis('Discovery: hit rate, less popular games'),
                scale=alt.Scale(domain=[0, max(table['Less popular hit rate'].max() * 1.2, 0.01)], nice=False)),
        tooltip=[alt.Tooltip('Model:N'), alt.Tooltip('Hit rate:Q', format='.1%'),
                 alt.Tooltip('Less popular hit rate:Q', format='.1%')])
    points = base.mark_circle(size=170, color=BLUE, opacity=1)
    names = base.mark_text(dy=-16, color=TEXT, fontSize=13).encode(text='Model:N')
    return (points + names).properties(background='transparent', height=340)


def genre_bars(long: pd.DataFrame, score_type: str, order: list) -> alt.LayerChart:
    """Horizontal bars for one genre score on the fixed score range, with a zero line and tooltips."""
    data = long[long['score_type'] == score_type]
    low, high = GENRE_SCORE_RANGE
    ticks = [t / 2 for t in range(math.ceil(low * 2), math.floor(high * 2) + 1)]  # every 0.5, 0 included
    x = alt.X('score:Q', title=None, scale=alt.Scale(domain=[low, high], clamp=True),
              axis=alt.Axis(values=ticks, format='.1~f', gridColor=GRID,
                            labelExpr="datum.value > 0 ? '+' + datum.label : datum.label"))
    bars = alt.Chart(data).mark_bar(color=BLUE, size=14).encode(
        x=x,
        y=alt.Y('genre:N', sort=order, title=None, axis=alt.Axis(labelLimit=180)),
        tooltip=[alt.Tooltip('genre:N', title='Genre'),
                 alt.Tooltip('played_games:Q', title='Played games'),
                 alt.Tooltip('score:Q', title=score_type, format='+.2f')],
    )
    zero = alt.Chart(pd.DataFrame({'score': [0.0]})).mark_rule(color=MUTED, strokeWidth=1).encode(x=x)
    return (bars + zero).properties(background='transparent', title=score_type, height=max(120, 26 * len(order)))
