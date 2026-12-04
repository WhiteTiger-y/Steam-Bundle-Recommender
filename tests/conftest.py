import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cleaning import common  # noqa: E402


def load_notebook_module(relative_path, name):
    """Import a numbered notebook source (cleaning/02_game_cleaning.py) as a module."""
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='session')
def config():
    return common.load_config(ROOT)


@pytest.fixture(scope='session')
def spark(config):
    session = common.start_spark(config, 'SteamTests')
    yield session
    session.stop()
