"""The graphstore-backed read commands on a machine with no ingested store.

`find` / `describe` / `diff` must report "upload a bundle first" instead of
creating an empty `papyri.db` and crashing on `no such table: nodes`.
"""

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from papyri import app
from papyri.graphstore import GraphStore, StoreNotInitialisedError

runner = CliRunner()


def test_graphstore_missing_db_is_not_created(tmp_path: Path) -> None:
    db = tmp_path / "papyri.db"
    with pytest.raises(StoreNotInitialisedError):
        GraphStore(tmp_path)
    assert not db.exists()


def test_graphstore_db_without_schema(tmp_path: Path) -> None:
    db = tmp_path / "papyri.db"
    sqlite3.connect(db).close()
    with pytest.raises(StoreNotInitialisedError):
        GraphStore(tmp_path)


def test_graphstore_db_defaults_under_root(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "papyri.db")
    conn.execute(
        "CREATE TABLE nodes (id INTEGER PRIMARY KEY, package, version, category,"
        " identifier, has_blob, digest)"
    )
    conn.execute(
        "INSERT INTO nodes VALUES (1, 'pkg', '1.0', 'module', 'pkg.f', 1, NULL)"
    )
    conn.commit()
    conn.close()
    store = GraphStore(tmp_path)
    assert [k.path for k in store.glob(("pkg", None, None, None))] == ["pkg.f"]


@pytest.fixture
def fresh_store(tmp_path: Path, monkeypatch: Any) -> Path:
    monkeypatch.setattr("papyri.config.ingest_dir", tmp_path)
    monkeypatch.setattr("papyri.config.ingest_db", tmp_path / "papyri.db")
    return tmp_path


@pytest.mark.parametrize(
    "argv",
    [
        ["find", "Math"],
        ["describe", "numpy.linspace"],
        ["diff", "numpy", "1.0", "2.0"],
    ],
)
def test_read_commands_on_fresh_machine(fresh_store: Path, argv: list[str]) -> None:
    result = runner.invoke(app, argv)
    assert result.exit_code == 1, result.output
    assert "error: no ingested documents" in result.output
    assert "Traceback" not in result.output
    assert not (fresh_store / "papyri.db").exists()
