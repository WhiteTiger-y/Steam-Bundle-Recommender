"""Shared table loading and the chosen player, for every page.

Pages call ``load_table(name)``: each table is read once from the configured
data folder (``app/settings.py``), checked against the data contract, and
cached by Streamlit. Nothing here touches Spark.

The chosen player lives in ``st.session_state[PLAYER_KEY]`` so that every page
sees the same one: the Player lookup page sets it, other pages read it with
``chosen_player()``.
"""
import pandas as pd
import streamlit as st

from app.contract import ContractError, RunSettings, read_table, run_settings
from app.settings import data_dir

PLAYER_KEY = 'player_id'


@st.cache_data(show_spinner='Loading tables...')
def _load(folder_text: str, name: str) -> pd.DataFrame:
    return read_table(folder_text, name)


def load_table(name: str) -> pd.DataFrame:
    """One contract table from the configured data folder (cached; raises ContractError if invalid)."""
    return _load(str(data_dir()), name)


def load_or_stop(name: str) -> pd.DataFrame:
    """``load_table``, but a missing or invalid table shows an error and stops the page."""
    try:
        return load_table(name)
    except FileNotFoundError:
        st.error(f'Table `{name}` is missing from `{data_dir()}`. See the Home page for the data check.')
    except ContractError as error:
        st.error(f'Table `{name}` breaks the data contract (docs/data_contract.md):')
        for problem in error.problems:
            st.write(f'- {problem}')
    st.stop()


def run_settings_or_stop() -> RunSettings:
    """The run's settings (table run_settings): edges for tier, evaluation-group and band labels."""
    return run_settings(load_or_stop('run_settings'))


def chosen_player() -> str | None:
    return st.session_state.get(PLAYER_KEY)


def choose_player(user_id: str | None) -> None:
    st.session_state[PLAYER_KEY] = user_id
