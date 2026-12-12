"""App settings: where the tables are, and the salt for anonymized player IDs.

The app never touches Spark or the cleaning run folders directly: it reads the
exported tables in one folder. By default that is the mock data in
``app/mock_data``; point ``STEAM_APP_DATA_DIR`` at the frozen run's export to
use real data. A relative path is taken from the repository root.

    STEAM_APP_DATA_DIR=data/app_export streamlit run app/Home.py

Player IDs in the app tables are salted hashes of the Steam username (see
``app.contract.anonymize_user_id``). The salt is fixed so that every export
gives a player the same ID; set ``STEAM_APP_USER_ID_SALT`` to use another one.

Labels that depend on pipeline settings (tier descriptions, evaluation groups,
popularity bands) come from the exported ``run_settings`` table, so they always
match the run the tables were computed from; the app never reads config/.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOCK_DATA_DIR = ROOT / 'app' / 'mock_data'
DATA_DIR_ENV = 'STEAM_APP_DATA_DIR'
LIVE_DIR_ENV = 'STEAM_APP_LIVE_DIR'
DEFAULT_LIVE_DIR = Path('data/app_live')   # written by python -m app.live_model
API_KEY_ENV = 'STEAM_API_KEY'
USER_ID_SALT_ENV = 'STEAM_APP_USER_ID_SALT'
DEFAULT_USER_ID_SALT = 'steam-bundle-recommender-v1'


def data_dir() -> Path:
    """The folder holding the app's Parquet tables (mock data unless overridden)."""
    value = os.environ.get(DATA_DIR_ENV, '').strip()
    if not value:
        return MOCK_DATA_DIR
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def live_dir() -> Path:
    """The folder with the model for looking up a Steam account (app/live_model.py); it may not exist."""
    path = Path(os.environ.get(LIVE_DIR_ENV, '').strip() or DEFAULT_LIVE_DIR).expanduser()
    return path if path.is_absolute() else ROOT / path


def steam_api_key() -> str:
    """The Steam Web API key, from the environment only; '' when it is not set. Never show or save it."""
    return os.environ.get(API_KEY_ENV, '').strip()


def using_mock_data() -> bool:
    return data_dir().resolve() == MOCK_DATA_DIR.resolve()


def user_id_salt() -> str:
    """The salt for player IDs: fixed by default, so every export gives the same IDs."""
    return os.environ.get(USER_ID_SALT_ENV, '').strip() or DEFAULT_USER_ID_SALT
