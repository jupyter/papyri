"""Filesystem locations for papyri's local data + ingest stores.

Paths are constants; directory creation is opt-in via ``ensure_dirs()``
so importing this module from a test, type-check, or read-only CLI
command doesn't fork directories under ``~/.papyri/``. Writers
(``papyri gen``) call ``ensure_dirs()`` themselves.

The ingest store is written by the viewer, so ``ingest_dir`` / ``ingest_db``
honour the same ``PAPYRI_INGEST_DIR`` / ``PAPYRI_INGEST_DB`` overrides as
``viewer/src/shared/lib/paths.ts`` — otherwise the Python readers would inspect a
different store than the one the viewer serves.
"""

import os
from os.path import expanduser
from pathlib import Path

base_dir = Path(expanduser("~/.papyri/"))

ingest_dir = Path(
    os.environ.get("PAPYRI_INGEST_DIR") or base_dir / "ingest"
).expanduser()
ingest_db = Path(
    os.environ.get("PAPYRI_INGEST_DB") or ingest_dir / "papyri.db"
).expanduser()
data_dir = base_dir / "data"
user_config_path = base_dir / "config.toml"


def ensure_dirs() -> None:
    """Create the per-user papyri directories if they don't already exist."""
    base_dir.mkdir(parents=True, exist_ok=True)
    ingest_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
