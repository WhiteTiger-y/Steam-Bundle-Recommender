"""About: what the project is, where the data comes from, and whether the tables pass the data contract."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.contract import read_table, run_settings, validate_folder  # noqa: E402
from app.settings import DATA_DIR_ENV, data_dir, using_mock_data  # noqa: E402

st.title('About')
st.write('This project recommends Steam game bundles to individual players. A bundle has 3-5 games: one well-known '
         'game the player is likely to want and lesser-known games that match their taste, priced using historical list prices.')
st.markdown('''
#### How it works
1. **Clean** the public Steam data: who owns and plays what, reviews, prices and real bundles.
2. **Recommend** games for each player with several models, and test them on games hidden from the models
   (see Comparison).
3. **Build bundles** from the recommendations, inside a budget estimated from the player's own library.
4. **Explain** each pick. ALS links titles with similar play patterns. FP-Growth finds pairs often played
   together after the bundle is built.

**Discovery picks** are games outside the most-played group. This label measures popularity, not quality.
The budget comes from historical list prices in the library, with a typical budget for players with fewer
than three paid games. The displayed discount is estimated from historical bundles.

#### About the data
The comparison and demo profiles use 2016 play history and 2017–18 prices. The optional 2026 live model
uses public libraries and the [FronkonGames catalog](https://huggingface.co/datasets/FronkonGames/steam-games-dataset).
Catalog prices are snapshots. Bundle discounts are simulated.
Players are shown by anonymized ID only. Game images load from Steam's public image server.
This is a student project, not affiliated with Valve or Steam.
''')

folder = data_dir()
st.markdown('#### Data check')
if using_mock_data():
    st.info(f'Showing **mock data** from `{folder}`. Set `{DATA_DIR_ENV}` to use an exported run.')
else:
    st.write(f'Reading tables from `{folder}`.')

if not folder.is_dir():
    st.error(f'The data folder does not exist: `{folder}`')
    st.stop()


@st.cache_data(show_spinner='Checking the tables against the data contract...')
def check(folder_text):
    return validate_folder(folder_text)


problems = check(str(folder))
if any(problems.values()):
    st.error('Some tables break the data contract (docs/data_contract.md):')
    for found in problems.values():
        for problem in found:
            st.write(f'- {problem}')
else:
    checked = [name for name in problems if name != 'cross-table']
    st.success(f'All {len(checked)} tables pass the data contract: ' + ', '.join(f'`{n}`' for n in checked))
    run = run_settings(read_table(folder, 'run_settings'))
    sample = ('every player' if run.demo_players_per_tier is None
              else f'a demo sample of up to {run.demo_players_per_tier} players per tier')
    st.write(f'Run `{run.run_id}` ({run.mode} mode), exported {run.exported_at}, with {sample}.')
    if run.mode == 'sample':
        st.warning('This export comes from a **sample** pipeline run: it does not cover the full dataset.')
