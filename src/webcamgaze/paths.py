"""Where settings, models and recordings live.

The plan keeps user data out of the working directory: on Windows it goes under
%LOCALAPPDATA%\\WebCamGaze. WEBCAMGAZE_HOME overrides the location everywhere.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def data_home() -> Path:
    override = os.environ.get("WEBCAMGAZE_HOME")
    if override:
        root = Path(override)
    elif sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "WebCamGaze"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "webcamgaze"
    root.mkdir(parents=True, exist_ok=True)
    return root


def models_dir() -> Path:
    d = data_home() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def sessions_dir() -> Path:
    d = data_home() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir() -> Path:
    d = data_home() / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d
