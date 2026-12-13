"""Steam Bundle Recommender demo app: the entrypoint, with the menu shared by every page.

Run from the repository root:

    streamlit run app/Home.py

The app reads exported Parquet tables only (see ``app/settings.py`` for where
from), never Spark. This file sets the look and the top menu; the content is in
``app/pages/``. The start page is Store > Featured.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import ui  # noqa: E402
from app.components import (ABOUT_PAGE, BUNDLES_PAGE, COMPARISON_PAGE, FEATURED_PAGE, INSIGHTS_PAGE,  # noqa: E402
                            LIBRARY_PAGE, RECS_PAGE)
from app.settings import using_mock_data  # noqa: E402

st.set_page_config(page_title='Steam Bundle Recommender', layout='wide')
st.html(ui.CSS)
st.logo(str(ROOT / 'app' / 'assets' / 'logo.svg'), size='large')

page = st.navigation({
    'Store': [
        st.Page(FEATURED_PAGE, title='Featured', icon=':material/storefront:', default=True),
        st.Page(BUNDLES_PAGE, title='Bundle Recommendations', icon=':material/deployed_code:', url_path='bundles'),
        st.Page(RECS_PAGE, title='Recommended Games', icon=':material/recommend:', url_path='recommended'),
    ],
    '': [
        st.Page(LIBRARY_PAGE, title='Library', url_path='library'),
        st.Page(COMPARISON_PAGE, title='Comparison', url_path='comparison'),
        st.Page(INSIGHTS_PAGE, title='Insights', url_path='insights'),
        st.Page(ABOUT_PAGE, title='About', url_path='about'),
    ],
}, position='top')
st.html(ui.strip(using_mock_data()))
page.run()
