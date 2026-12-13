"""Shared table loading and the chosen player, for every page.

Pages call ``load_table(name)``: each table is read once from the configured
data folder (``app/settings.py``), checked against the data contract, and
cached by Streamlit. Nothing here touches Spark.

The chosen player lives in ``st.session_state[PLAYER_KEY]`` so that every page
sees the same one: the Library page and the Random player button set it, other pages read it with
``chosen_player()``.

A Steam account looked up on the Library page (app/live.py) lives in
``st.session_state[LIVE_KEY]``: its rows are added to the tables this session
reads, so every page shows it like any other player. Other sessions never see
it, and it is gone when the session ends.
"""
import pandas as pd
import streamlit as st

from app.contract import ContractError, RunSettings, read_table, run_settings, table_path
from app.settings import data_dir

PLAYER_KEY = 'player_id'
LIVE_KEY = 'live_account'


@st.cache_data(show_spinner='Loading tables...')
def _load(folder_text: str, name: str) -> pd.DataFrame:
    return read_table(folder_text, name)


def load_table(name: str) -> pd.DataFrame:
    """One contract table from the configured data folder (cached; raises ContractError if invalid)."""
    return _load(str(data_dir()), name)


def live_account():
    """The Steam account looked up in this session (app.live.LiveAccount), or None."""
    return st.session_state.get(LIVE_KEY)


def using_2026() -> bool:
    account = live_account()
    return bool(account and account.dataset == '2026' and chosen_player() == account.user_id)


def with_live(name: str, table: pd.DataFrame) -> pd.DataFrame:
    """``table`` plus this session's Steam account rows, if there are any."""
    account = live_account()
    rows = account.tables.get(name) if account else None
    if account and account.dataset == '2026' and name != 'player_profile':
        return rows if using_2026() and rows is not None else table
    if rows is None or rows.empty:
        return table
    if name == 'games':
        rows = rows[~rows['item_id'].isin(table['item_id'])]
    return pd.concat([table, rows], ignore_index=True)


def load_or_stop(name: str, live: bool = True) -> pd.DataFrame:
    """``load_table``, but a missing or invalid table shows an error and stops the page.

    ``live``: include the Steam account looked up in this session, if any.
    """
    try:
        table = load_table(name)
        return with_live(name, table) if live else table
    except FileNotFoundError:
        st.error(f'Table `{name}` is missing from `{data_dir()}`. See the About page for the data check.')
    except ContractError as error:
        st.error(f'Table `{name}` breaks the data contract (docs/data_contract.md):')
        for problem in error.problems:
            st.write(f'- {problem}')
    st.stop()


def load_optional(name: str) -> pd.DataFrame | None:
    """An optional table (contract.OPTIONAL_TABLES), or None when this export does not have it."""
    if not table_path(data_dir(), name).is_file():
        return None
    return load_or_stop(name, live=False)


def run_settings_or_stop() -> RunSettings:
    """The run's settings (table run_settings): edges for tier, evaluation-group and band labels."""
    return run_settings(load_or_stop('run_settings'))


def chosen_player() -> str | None:
    return st.session_state.get(PLAYER_KEY)


def player_label(user_id: str) -> str:
    account = live_account()
    return f'{user_id} (Steam account)' if account and account.user_id == user_id else user_id


def choose_player(user_id: str | None) -> None:
    st.session_state[PLAYER_KEY] = user_id
