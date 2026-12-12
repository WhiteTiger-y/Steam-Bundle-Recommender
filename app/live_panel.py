"""The "Use a Steam account" box on the Library page.

It needs the live model folder (app/live_model.py), a matching historical run or a verified 2026 package,
the project's full requirements, and a Steam Web API key in STEAM_API_KEY. With mock data the box is not shown: the games are made up.
"""
import streamlit as st

from app import live_model
from app.contract import RunSettings
from app.data import LIVE_KEY, choose_player, chosen_player, live_account
from app.settings import API_KEY_ENV, live_dir, steam_api_key


@st.cache_resource(show_spinner='Loading the model...')
def _model(folder_text: str, modified: float):
    return live_model.load(folder_text)


def _setup_problem(run: RunSettings) -> str | None:
    """What is missing for the lookup, or None when it can run."""
    settings = live_dir() / live_model.SETTINGS
    if not settings.is_file():
        return (f'The model files are not in `{live_dir()}`. Create them from the finished run: '
                '`python -m app.live_model <run folder>`.')
    try:
        meta = _model(str(live_dir()), settings.stat().st_mtime).settings
    except (OSError, KeyError, ValueError):
        return 'The live model package is incomplete or inconsistent. Rebuild it before looking up a player.'
    if meta.get('dataset') != '2026' and meta['run_id'] != run.run_id:
        return 'The model files come from another run than the data shown. Create them again from the same run.'
    if not steam_api_key():
        return (f'Set `{API_KEY_ENV}` in the terminal before starting the app. Get a key at '
                'https://steamcommunity.com/dev/apikey and keep it private.')
    return None


def _remove() -> None:
    account = st.session_state.pop(LIVE_KEY, None)
    if account and chosen_player() == account.user_id:
        choose_player(None)


def steam_account_panel(run: RunSettings) -> None:
    if run.mode == 'mock':
        return
    account = live_account()
    with st.expander('Use a Steam account', icon=':material/person_add:', expanded=account is not None):
        problem = _setup_problem(run)
        if problem:
            st.info(problem)
            return
        meta = _model(str(live_dir()), (live_dir() / live_model.SETTINGS).stat().st_mtime).settings
        st.caption(f"Live model · {meta.get('dataset', '2016')} · {meta['run_id']}")
        with st.form('steam_account', border=False):
            entry, button = st.columns([4, 1], vertical_alignment='bottom')
            text = entry.text_input('Steam ID, profile name or profile link', placeholder='e.g. 7656119...')
            submitted = button.form_submit_button('Load library', width='stretch')
        st.caption('Use your own account, or one whose owner agreed. "Game details" must be Public in the Steam '
                   'privacy settings. The library stays in this browser session and is not saved.')
        if submitted:
            _remove()
            try:
                from app import live  # needs the full requirements.txt (the models import PySpark)
            except ImportError:
                st.error('The Steam lookup needs every package in `requirements.txt`.')
                return
            try:
                with st.spinner('Reading the library and building bundles...'):
                    steam_id, games = live.fetch_library(text, steam_api_key())
                    folder = live_dir()
                    model = _model(str(folder), (folder / live_model.SETTINGS).stat().st_mtime)
                    account = live.live_account(model, steam_id, games)
            except live.LiveError as error:
                st.error(str(error))
                return
            st.session_state[LIVE_KEY] = account
            choose_player(account.user_id)
        if account:
            st.success(account.message)
            st.button('Remove this account', on_click=_remove)
