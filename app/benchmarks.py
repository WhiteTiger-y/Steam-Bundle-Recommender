"""Comparison views for a fixed, aggregate-only 2026 pilot report."""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.charts import TEXT, model_bars

REPORT = Path(__file__).with_name('benchmark_2026.json')
VIEWS = ('2016 · Historical', '2026 · Models', '2026 · Bundles')


def charts(table, measures):
    for col, (measure, description) in zip(st.columns(2), measures):
        col.markdown(f'**{measure}**')
        col.caption(description)
        col.altair_chart(model_bars(table, measure), width='stretch')


def table(frame, percentages):
    columns = {key: st.column_config.NumberColumn(format='percent') for key in percentages}
    st.dataframe(frame, hide_index=True, width='stretch', column_config=columns)


def individual(test):
    labels = {'popularity': 'Popular', 'als': 'ALS', 'boosted': 'ALS + discovery', 'blend': 'Blend'}
    frame = pd.DataFrame([{'Model': label, 'Hit@20': test[key]['hit'],
                           'NDCG@20': round(test[key]['ndcg'], 4), 'Coverage': test[key]['coverage'],
                           'Post-2016 hit rate': test[key]['recent_hit']} for key, label in labels.items()])
    st.subheader('Individual games')
    st.caption(f"{test['candidates']:,} candidates · Top 20 per player · {test['recent']} post-2016 targets")
    charts(frame, [('Hit@20', 'Players whose hidden game appeared in the first 20 picks.'),
                   ('Coverage', 'Share of candidate games recommended at least once.')])
    table(frame, ['Hit@20', 'Coverage', 'Post-2016 hit rate'])
    st.caption('NDCG gives more credit for hits near the top. The final column counts only targets released '
               'after 2016. The historical test uses a different split and player population.')


def bundles(report):
    st.subheader('Bundle benchmark')
    scenario = st.radio('Budget per bundle', ['All price tiers', '$15–$25 after discount'],
                        horizontal=True, key='benchmark_budget')
    limited = scenario.startswith('$')
    data = report['scenarios']['limited' if limited else 'default']
    models = data['models']
    n = report['individual']['accounts']
    eligible = data['eligible_targets']
    st.caption('Three styles × three bundles per player and model. '
               + ('All nine must fit the same price range.' if limited else
                  'Each style aims for one Cheap, one Medium and one High bundle.'))
    totals = sum(m['bundles'] for m in models.values())
    for col, (key, value) in zip(st.columns(3), [
            ('Bundles generated', f'{totals:,}'), ('Paid candidates', f"{report['paid_pool']:,}"),
            ('Eligible hidden games', f'{eligible} / {n}')]):
        col.metric(key, value)

    frame = pd.DataFrame([{'Model': name, 'Hits': m['hits'], 'Bundle hit rate': m['hit'],
                           'Eligible hit rate': m['eligible_hit'], 'Coverage': m['coverage'],
                           'Genre diversity': m['diversity'], 'Discovery share': m['discovery'],
                           **({'Co-play share': m['co_play'], 'Genres per bundle': round(m['genres_per_bundle'], 1)}
                              if 'co_play' in m else {}),  # reports made before the co-play bonus lack these
                           'Games per player': round(m['items_per_player'], 1)}
                          for name, m in models.items()])
    baseline = models['Popular']['hits']
    st.write(f"Compared with Popular, ALS + discovery recovered "
             f"**{models['ALS + discovery']['hits'] - baseline:+d}** hidden games and Blend recovered "
             f"**{models['Blend']['hits'] - baseline:+d}**. Each player contributed one target.")
    charts(frame, [('Bundle hit rate', 'Players whose hidden game appeared in any of their bundles.'),
                   ('Coverage', 'Share of paid candidates used across all players.')])
    table(frame, ['Bundle hit rate', 'Eligible hit rate', 'Coverage', 'Genre diversity', 'Discovery share',
                  *(['Co-play share'] if 'Co-play share' in frame else [])])
    st.caption('Eligible hit rate counts targets in the paid catalog before budget limits. '
               'Bundle hit rate includes every player. Bundles expose more games than a top-20 list.')

    st.markdown('#### Where did the hits come from?')
    hits = pd.DataFrame([{'Model': name, 'Style': style, 'Hits': count, 'Order': order}
                         for name, m in models.items()
                         for order, (style, count) in enumerate(m['style_hits'].items())])
    bars = alt.Chart(hits).mark_bar(size=24).encode(
        x=alt.X('Hits:Q', stack='zero', title='Hidden games recovered', axis=alt.Axis(tickMinStep=1)),
        y=alt.Y('Model:N', sort=list(models), title=None, axis=alt.Axis(labelLimit=160, labelColor=TEXT)),
        color=alt.Color('Style:N', scale=alt.Scale(domain=hits.Style.unique().tolist(),
                                                   range=['#60c5fb', '#bb9dff', '#abd653']),
                        legend=alt.Legend(orient='top', title=None)),
        order=alt.Order('Order:Q'), tooltip=['Model:N', 'Style:N', 'Hits:Q'])
    st.altair_chart(bars.properties(height=220, background='transparent'), width='stretch')
    st.caption('Best Match is Popular Picks for the popularity baseline.')
    with st.expander('Metric definitions and style counts'):
        st.dataframe(hits.pivot(index='Model', columns='Style', values='Hits').reindex(list(models)).reset_index(),
                     hide_index=True, width='stretch')
        st.write('Each hit counts one recovered game. Styles share a no-repeat rule and are built in order, '
                 'so later styles draw from a smaller pool. Popular uses the same style and price rules.')
        st.write('Genre diversity averages the fraction of unshared genres over pairs of games within each '
                 'bundle. Discovery share counts game slots with fewer than 100 pilot players. Co-play share is the '
                 'fraction of bundles with at least one FP-Growth rule between two of their games.')

    st.markdown('#### Delivery checks')
    check = 'Within budget' if limited else 'All nine combinations'
    checks = pd.DataFrame([{'Model': name, 'Complete sets': m['completion'],
                            check: m['compliance' if limited else 'tier_completion'],
                            'Repeated slots': m['duplicate_rate'], 'Owned slots': m['owned_violations'],
                            'Mean price': f"${m['mean_price']:.2f}"}
                           for name, m in models.items()])
    table(checks, ['Complete sets', check, 'Repeated slots'])
    st.caption('Complete sets require three bundles in each style. '
               + ('Within budget measures the share of generated bundles priced from $15 to $25.' if limited else
                  'All nine combinations measures players receiving all nine style and price combinations.'))
    st.caption(f"Local computation across all three models · Median {data['p50_ms']:.0f} ms · "
               f"95th percentile {data['p95_ms']:.0f} ms per player. Includes ranking and assembly, "
               "excludes network, explanations and page rendering.")


def render_2026(view):
    if not REPORT.is_file():
        st.info('The 2026 benchmark report is missing. Regenerate it with python -m steam_2026.benchmark_bundles_2026 data/steam_2026/<run> app/benchmark_2026.json.')
        return
    report = json.loads(REPORT.read_text())
    test = report['individual']
    st.caption(f"Frozen pilot · {test['accounts']} held-out accounts · One hidden played game per account · "
               f"Run {report['run_id']}")
    if view == VIEWS[1]:
        individual(test)
    else:
        bundles(report)
    st.caption('These results measure recovery of played games. They do not measure purchase intent. '
               'Loading a Steam account does not change this report.')
