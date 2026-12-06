"""Helpers shared by several CLI subcommands."""

from __future__ import annotations

from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from papyri.graphstore import GraphStore


def open_store() -> GraphStore:
    """Open the ingested graphstore, or exit with a clean error.

    Used by the read-only commands (``find``, ``describe``, ``diff``). On a
    fresh machine there is no store yet; say so instead of a ``no such
    table`` traceback.
    """
    from papyri.config import ingest_db, ingest_dir
    from papyri.graphstore import GraphStore, StoreNotInitialisedError

    try:
        return GraphStore(ingest_dir, ingest_db)
    except StoreNotInitialisedError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
