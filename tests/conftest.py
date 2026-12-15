# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared fixtures. Tests never read or write the user's real PWGui configuration or cache."""

from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture(autouse=True)
def isolated_config(tmp_path_factory, monkeypatch):
    path = tmp_path_factory.mktemp("config") / "config.toml"
    monkeypatch.setenv("PWGUI_CONFIG", str(path))
    monkeypatch.setenv("PWGUI_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
    for var in ("PWGUI_QE_BIN_DIR", "PWGUI_MPIRUN", "PWGUI_PSEUDO_DIRS"):
        monkeypatch.delenv(var, raising=False)
    return path


@pytest.fixture
def data_dir() -> Path:
    return DATA
