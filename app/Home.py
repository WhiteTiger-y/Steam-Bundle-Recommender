"""Steam Bundle Recommender demo app: start page.

Run from the repository root:

    streamlit run app/Home.py

The app reads exported Parquet tables only (see ``app/settings.py`` for where
from), never Spark.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.contract import TABLES, validate_folder  # noqa: E402
from app.settings import DATA_DIR_ENV, data_dir, using_mock_data  # noqa: E402

st.set_page_config(page_title='Steam Bundle Recommender', layout='wide')

st.title('Steam Bundle Recommender')
st.write('A personalized bundle of 3-5 Steam games per player: games that match their taste, '
         'good but little-known games, and a price that fits a budget.')

folder = data_dir()
st.subheader('Data')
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
    for name, found in problems.items():
        for problem in found:
            st.write(f'- {problem}')
else:
    st.success(f'All {len(TABLES)} tables pass the data contract: ' + ', '.join(f'`{n}`' for n in TABLES))

st.caption('Use the pages in the sidebar to look up a player.')
