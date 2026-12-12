"""Comparison: what the page is for, how the models compare on accuracy and discovery, and what their bundles
look like. The full results (every split, K, answer set and player group) are in the expander at the end.

The headline numbers are the test split when it is exported: every choice was made on validation, and test
was scored once, as the final result.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from app.benchmarks import VIEWS, render_2026  # noqa: E402
from app.bundles import PREFERRED_BUNDLE_MODEL
from app.charts import model_bars, trade_off  # noqa: E402
from app.comparison import (ANSWER_SET_HELP, ANSWER_SET_LABELS, DEFAULT_ANSWER_SET, DEFAULT_K,  # noqa: E402
                            DEFAULT_SPLIT, SPLIT_LABELS, accuracy_table, beyond_table, bundle_comparison,
                            headline_split, headline_table, key_findings, model_contrasts, model_order, options)
from app.contract import ALL_PLAYERS  # noqa: E402
from app.data import load_or_stop, run_settings_or_stop  # noqa: E402
from app.recommendations import model_choices  # noqa: E402

MODEL_NOTES = {  # models/README.md; keys are Track B's model names
    'global_popularity': 'The most-played games, the same list for everyone. The baseline to beat.',
    'genre_popularity': 'The most-played games in the genres the player likes.',
    'als_preference_weight_r64_a20': 'Learns taste from players with similar libraries.',
    'als_preference_weight_r64_a20_gem4': 'ALS, with lesser-known games moved up the list. Used to build the bundles.',
    'blend_als_pop_K10': 'Mixes ALS with popularity, trusting ALS more when the player has more history.',
}

st.title('Comparison')
view = st.segmented_control('Benchmark', VIEWS, default=VIEWS[0], label_visibility='collapsed')
if view and view != VIEWS[0]:
    render_2026(view)
    st.stop()

st.caption('Historical evaluation · 2016 snapshot only. Live Steam accounts are excluded.')
st.caption('We chose models on validation data. The final test measures whether the top 20 suggestions '
           'recover a game hidden from each player’s history.')

metrics = load_or_stop('metrics')
if metrics.empty:
    st.info('This export has no evaluation results (table `metrics` is empty).')
    st.stop()
run = run_settings_or_stop()
models = load_or_stop('models', live=False)
names, labels = model_order(models, metrics)
choices = model_choices(models)

# --- headline ------------------------------------------------------------------------
split = headline_split(metrics)
headline = headline_table(metrics, names, labels, split)
if not headline.empty:
    st.markdown('#### Key findings')
    contrasts = model_contrasts(headline)
    st.html(ui.findings(contrasts or key_findings(headline, choices.default if choices else None)))
    if contrasts:
        rates = headline.set_index('model')['Hit rate']
        plain = rates[PREFERRED_BUNDLE_MODEL.split('_gem')[0]]
        boosted = rates[PREFERRED_BUNDLE_MODEL]
        st.write(f'Boosting lesser-known games changes overall hit rate from **{plain:.2%}** to '
                 f'**{boosted:.2%}** ({(boosted - plain) * 100:+.2f} percentage points). '
                 'We use boosted ALS for bundles to surface more discoveries.')
        if choices and choices.default == 'blend_als_pop_K10' and choices.default in rates:
            st.write(f'For individual games, Blend scores **{rates[choices.default]:.2%}**. '
                     'It relies more on popular games when a player has little history.')
    st.caption(f'{SPLIT_LABELS[split]}, top {DEFAULT_K} games per player, all players in the evaluation.')
    notes = [f'- **{labels[m]}:** {MODEL_NOTES[m]}' for m in headline['model'] if m in MODEL_NOTES]
    if notes:
        with st.expander('What are these models?'):
            st.markdown('\n'.join(notes))

    st.markdown('#### Accuracy: does it predict what people play?')
    st.write(f'For each player we hid some games they had played, then asked each model for {DEFAULT_K} games. '
             'Hit rate is the share of hidden games that showed up in those lists. Higher is better.')
    st.altair_chart(model_bars(headline, 'Hit rate'), width='stretch')

    st.markdown('#### Discovery: does it go beyond the hits?')
    st.write('A model can score well by only suggesting famous games. These three measures show whether it also '
             'surfaces games a player may not have heard of. Higher means more discovery.')
    for col, (measure, title, text) in zip(st.columns(3), [
            ('Less popular hit rate', 'Less popular games found',
             'Hit rate, counting only hidden games outside the most-played ones.'),
            ('Catalog coverage', 'Catalog coverage',
             'Share of all recommendable games that appear in at least one list.'),
            ('Lesser-known share', 'Lesser-known share',
             'Share of recommended games outside the most-played ones.')]):
        col.markdown(f'**{title}**')
        col.altair_chart(model_bars(headline, measure, compact=True), width='stretch')
        col.caption(text)

    st.markdown('#### The trade-off')
    st.write('Pushing lesser-known games up the list usually costs some accuracy. The best place to be is the top '
             'right: accurate and good at discovery.')
    st.altair_chart(trade_off(headline), width='stretch')

# --- bundles ---------------------------------------------------------------------------
st.markdown('#### Bundles: what does each model put in them?')
st.write('Both sets of bundles follow the same rules for size, price and budget. They differ in which games they '
         'pick from.')
profile = load_or_stop('player_profile', live=False)  # the export only, not a Steam account just looked up
bundle_rows = bundle_comparison(load_or_stop('bundles', live=False), load_or_stop('games', live=False), names, labels, len(profile))
if bundle_rows.empty:
    st.info('This export has no bundles to compare.')
else:
    percent = st.column_config.NumberColumn
    st.dataframe(bundle_rows, hide_index=True, width='stretch', column_config={
        'Players with bundles': percent(format='percent', help='Share of the exported players.'),
        'Bundles': percent(format='localized'),
        'Within budget': percent(format='percent', help="Built without widening the player's budget."),
        'Median price': percent(format='$%.2f'),
        'Different games': percent(format='localized', help='How many different games appear in any bundle.'),
        'Lesser-known games': percent(format='percent', help='Share of bundle games outside the most-played ones.'),
        'With a co-play reason': percent(format='percent', help='Has a "why these go together" line.'),
    })
    sample = ('' if run.demo_players_per_tier is None else
              f' They cover the {len(profile):,} players in this export, with up to {run.demo_players_per_tier} from '
              'each activity tier, so they do not describe all players.')
    st.caption('These figures describe the bundles. They do not show whether players would buy them: the '
               f'bundles themselves have not been tested.{sample}')

# --- detailed results --------------------------------------------------------------------
with st.expander('Detailed results: choose the split, list length and players'):
    opts = options(metrics, run.eval_groups)

    left, mid, right = st.columns([2, 1, 2])
    split = left.radio('Split', opts.splits, index=opts.default(opts.splits, DEFAULT_SPLIT), horizontal=True,
                       format_func=lambda s: SPLIT_LABELS.get(s, s),
                       help='Every choice was made on validation; test is scored once, as the final result.')
    k = mid.selectbox('K (list length)', opts.ks, index=opts.default(opts.ks, DEFAULT_K))
    answer_set = right.selectbox('Hidden games counted', opts.answer_sets,
                                 index=opts.default(opts.answer_sets, DEFAULT_ANSWER_SET),
                                 format_func=lambda a: ANSWER_SET_LABELS.get(a, a))
    st.caption(ANSWER_SET_HELP.get(answer_set, ''))
    if 'test' not in opts.splits:
        st.caption('No test results in this export yet.')

    # --- accuracy ------------------------------------------------------------------------
    st.markdown(f'##### Accuracy at {k}')
    group = st.radio('Players', opts.eval_groups, horizontal=True,
                     format_func=lambda g: 'All players' if g == ALL_PLAYERS else f'{g} training games',
                     help='Evaluation groups by how many games the player has in training.')
    accuracy = accuracy_table(metrics, names, labels, split, k, answer_set, group)
    if accuracy.empty:
        st.info('No results for this choice.')
    else:
        st.dataframe(accuracy, hide_index=True, width='content',
                     column_config={
                         'Hit rate': st.column_config.NumberColumn(
                             format='percent', help=f'Share of hidden games found in the top {k}.'),
                         'NDCG': st.column_config.NumberColumn(
                             format='%.3f', help='Like hit rate, but a hit counts more the higher it is ranked.'),
                         'Answers': st.column_config.NumberColumn(help='Hidden games counted.'),
                     })
        if accuracy['Hit rate'].isna().any():
            st.caption('Empty cells: no hidden games of this kind in the group.')

    # --- beyond accuracy -----------------------------------------------------------------
    st.markdown(f'##### What the top {k} lists contain')
    st.caption('Over the lists of every player in the split, so these do not change with the players or hidden '
               'games chosen above.')
    beyond = beyond_table(metrics, names, labels, split, k)
    if beyond.empty:
        st.info('No coverage or popularity numbers for this choice.')
    else:
        share = st.column_config.NumberColumn
        st.dataframe(beyond, hide_index=True, width='content',
                     column_config={
                         'Catalog coverage': share(format='percent', help='Share of recommendable games that appear in '
                                                                          'at least one list.'),
                         'Popular': share(format='percent', help='Share of recommended games in the popular band.'),
                         'Mid': share(format='percent', help='Share in the mid band.'),
                         'Little-known': share(format='percent', help='Share in the niche band: the hidden-gem side.'),
                         'Novelty (bits)': share(format='%.2f', help='Higher means less commonly played games.'),
                     })
