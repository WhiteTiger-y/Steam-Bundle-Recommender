"""App settings: where the tables are, and the salt for anonymized player IDs.

The app never touches Spark or the cleaning run folders directly: it reads the
exported tables in one folder. By default that is the mock data in
``app/mock_data``; point ``STEAM_APP_DATA_DIR`` at the frozen run's export to
use real data. A relative path is taken from the repository root.

    STEAM_APP_DATA_DIR=data/app_export streamlit run app/Home.py

Player IDs in the app tables are salted hashes of the Steam username (see
``app.contract.anonymize_user_id``). The salt is fixed so that every export
gives a player the same ID; set ``STEAM_APP_USER_ID_SALT`` to use another one.

A few labels follow the pipeline settings (``pipeline_config``): for example
the tier descriptions use ``user_tier_edges``. Use the frozen run's settings
so the labels match how the exported tiers were computed.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOCK_DATA_DIR = ROOT / 'app' / 'mock_data'
DATA_DIR_ENV = 'STEAM_APP_DATA_DIR'
USER_ID_SALT_ENV = 'STEAM_APP_USER_ID_SALT'
DEFAULT_USER_ID_SALT = 'steam-bundle-recommender-v1'


def data_dir() -> Path:
    """The folder holding the app's Parquet tables (mock data unless overridden)."""
    value = os.environ.get(DATA_DIR_ENV, '').strip()
    if not value:
        return MOCK_DATA_DIR
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def using_mock_data() -> bool:
    return data_dir().resolve() == MOCK_DATA_DIR.resolve()


def user_id_salt() -> str:
    """The salt for player IDs: fixed by default, so every export gives the same IDs."""
    return os.environ.get(USER_ID_SALT_ENV, '').strip() or DEFAULT_USER_ID_SALT


def pipeline_config(root: Path = ROOT) -> dict:
    """The pipeline settings: config/local.example.json, overridden by config/local.json if it exists.

    The same merge as cleaning.common.load_config, which the app cannot import
    because it starts Spark. Only the keys the app needs are checked (see below).
    """
    config = json.loads((root / 'config' / 'local.example.json').read_text(encoding='utf-8'))
    local = root / 'config' / 'local.json'
    if local.exists():
        config.update(json.loads(local.read_text(encoding='utf-8')))
    return config


def _increasing_ints(config, key, length):
    """Same rule as cleaning.common._increasing_ints."""
    values = config.get(key)
    if (not isinstance(values, list) or len(values) != length or any(type(v) is not int or v < 1 for v in values)
            or sorted(set(values)) != values):
        raise ValueError(f'{key} must be {length} increasing positive integers, got {values!r}')
    return tuple(values)


def user_tier_edges(config: dict | None = None) -> tuple[int, int]:
    """(low, high): cold below low played games, medium below high, warm from high (user_tier_edges)."""
    return _increasing_ints(pipeline_config() if config is None else config, 'user_tier_edges', 2)
