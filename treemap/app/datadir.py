"""Where the app keeps its mutable files (config.json, secrets.json, captures/, ...).

Standalone:  the project folder (next to app.py).
HA add-on:   TREEMAP_DATA=/data (persistent across add-on updates).
"""
import os
import shutil
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("TREEMAP_DATA") or CODE_DIR)
DEFAULTS_DIR = CODE_DIR / "defaults"          # bundled defaults (add-on build)


def path(name):
    """Absolute path of a data file/dir inside DATA_DIR."""
    return DATA_DIR / name


def migrate_defaults():
    """First run: create DATA_DIR and copy bundled default config.json if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "captures").mkdir(exist_ok=True)
    dst = DATA_DIR / "config.json"
    if dst.exists():
        return False
    for src in (DEFAULTS_DIR / "config.json", CODE_DIR / "config.json"):
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
            return True
    return False
