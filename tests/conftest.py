import importlib.machinery
import importlib.util

import pytest

from file_index.config import Config
from file_index.index import Index


@pytest.fixture
def tmp_env(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    cfg = Config()
    cfg.roots = [root]
    cfg.data_dir = tmp_path / "state"
    cfg.data_dir.mkdir()
    cfg.config_path = tmp_path / "config.yaml"  # never the user's real config
    index = Index(cfg.db_path)
    yield cfg, index, root
    index.close()


@pytest.fixture(autouse=True)
def whisper_available(monkeypatch):
    """Report faster-whisper as installed whether or not this environment has it.
    Tests about the missing-whisper path patch find_spec to None themselves."""
    real_find_spec = importlib.util.find_spec

    def find_spec(name, package=None):
        if name == "faster_whisper":
            return importlib.machinery.ModuleSpec(name, None)
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
