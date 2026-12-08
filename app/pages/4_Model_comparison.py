"""Model comparison: hit rate and NDCG per model from the evaluation results (table ``metrics``), plus
coverage, popularity-band shares and novelty of the lists.

Validation is shown first: every choice was made on it. Test is the final result.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.comparison import (ANSWER_SET_HELP, ANSWER_SET_LABELS, DEFAULT_ANSWER_SET, DEFAULT_K,  # noqa: E402
                            DEFAULT_SPLIT, SPLIT_LABELS, accuracy_table, beyond_table, model_order, options)
from app.contract import ALL_PLAYERS  # noqa: E402
from app.data import load_or_stop, run_settings_or_stop  # noqa: E402

st.set_page_config(page_title='Model comparison', layout='wide')
st.title('Model comparison')

metrics = load_or_stop('metrics')
if metrics.empty:
    st.info('This export has no evaluation results (table `metrics` is empty).')
    st.stop()
run = run_settings_or_stop()
names, labels = model_order(load_or_stop('models'), metrics)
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
st.markdown(f'#### Accuracy at {k}')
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
st.markdown(f'#### What the top {k} lists contain')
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
