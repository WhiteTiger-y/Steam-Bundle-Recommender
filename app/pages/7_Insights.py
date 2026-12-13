"""Insights: player groups (models/09), games played together (FP-Growth) and how long each pipeline stage takes."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.data import load_optional, load_or_stop  # noqa: E402
from app.insights import STAGE_LABELS, bars, duration, group_table, pattern_table, runtime_table  # noqa: E402

st.title('Insights')
st.caption('What the 2016 data says about players and games, and what it takes to process it.')
number = st.column_config.NumberColumn
groups_tab, patterns_tab, runtime_tab = st.tabs(['Player groups', 'Games played together', 'Pipeline run time'])

with groups_tab:
    segments = load_optional('segments')
    if segments is None or segments.empty:
        st.info('This export has no player groups yet. Run `models/09_player_segments`, then export the run again.')
    else:
        st.write('Players grouped by library size, hours, unplayed games, focus on one game and genres. '
                 'Players with nothing to compare have their own groups.')
        table = group_table(segments)
        st.altair_chart(bars(table, 'Group', 'Share', 'label'), width='stretch')
        st.dataframe(table.drop(columns='label'), hide_index=True, width='stretch', column_config={
            'Players': number(format='localized'), 'Share': number(format='percent'),
            'Games owned': number(format='%.0f', help='Median per player.'),
            'Hours played': number(format='localized', help='Median per player.'),
            'Never played': number(format='percent', help='Average share of owned games never played.'),
            'In top game': number(format='percent', help='Average share of playtime in the most-played game.'),
            'Plays more': st.column_config.TextColumn(help='Genres played at least 10% more than the average player.')})
        st.caption(f'All {int(table["Players"].sum()):,} players of the run: Australian Steam users in 2016, '
                   'not all Steam players.')

with patterns_tab:
    rules = load_optional('co_play_rules')
    if rules is None or rules.empty:
        st.info('This export has no co-play patterns yet. Run `models/07_bundles`, then export the run again.')
    else:
        games = load_or_stop('games', live=False)
        st.write('Pairs of games that the same people play more often than chance. Bundles favor games that have '
                 'such a link with their main game.')
        names = games.drop_duplicates('item_id').set_index('item_id')['name']
        starts = sorted(rules['antecedent_item_id'].unique(), key=lambda i: str(names.get(i)).casefold())
        pick, common = st.columns([3, 2], vertical_alignment='bottom')
        game = pick.selectbox('Players of', starts, index=None, placeholder='Any game', format_func=names.to_dict().get)
        support = common.select_slider('Seen in at least', [0.0, 0.001, 0.005, 0.01, 0.05], value=0.005,
                                       format_func=lambda v: 'any share' if not v else f'{v:.1%} of players',
                                       help='Very high links are often parts of one series that few people play. '
                                            'Raise this to see patterns shared by more players.')
        lesser = st.toggle('Only lesser-known second games')
        table = pattern_table(rules, games, game, lesser, support)
        if table.empty:
            st.info('No pattern matches. Lower the share or choose another game.')
        else:
            st.dataframe(table, hide_index=True, width='stretch', column_config={
                'Players of': st.column_config.TextColumn(width=300), 'Also play': st.column_config.TextColumn(width=300),
                'Times as likely': number(format='%.1fx', help='Lift: compared with all players.'),
                'Share who do': number(format='percent', help='Confidence.'),
                'Seen in': number(format='percent', help='Support: share of player lists with both games.')})
        st.caption(f'{len(rules):,} FP-Growth rules from each player\'s 30 most-played paid games, training data only. '
                   'Playing two games together does not mean one leads to the other.')

with runtime_tab:
    runtimes = load_optional('stage_runtimes')
    if runtimes is None or runtimes.empty:
        st.info('This export has no run times yet. Measure them with `python tools/time_stages.py`, '
                'then export the run again.')
    else:
        table = runtime_table(runtimes)
        first = runtimes.iloc[0]
        st.metric('Total for the stages below', duration(table['Seconds'].sum()))
        st.altair_chart(bars(table, 'Stage', 'Seconds', 'Time'), width='stretch')
        with st.expander('Table'):
            st.dataframe(table.drop(columns='Seconds'), hide_index=True, width='stretch',
                         column_config={'Share': number(format='percent')})
        for r in runtimes.dropna(subset=['note']).itertuples():
            st.caption(f'{STAGE_LABELS.get(r.stage, r.stage)}: {r.note}.')
        setups = runtimes[['machine', 'spark_master', 'driver_memory', 'mode']].drop_duplicates()
        st.caption(' · '.join(f'{r.machine}, Spark {r.spark_master}, {r.driver_memory} driver memory, {r.mode} data'
                              for r in setups.itertuples())
                   + '. One measurement per stage, with Spark start-up and writing the outputs.')
