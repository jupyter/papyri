"""``papyri gen`` — produce a DocBundle from a TOML configuration file."""

from __future__ import annotations

from typing import Annotated

import typer


def _find_toml() -> list[str]:
    from glob import glob

    return glob("**/*.toml", recursive=True)


def gen(
    file: Annotated[
        str,
        typer.Argument(
            help="toml configuration file",
            autocompletion=_find_toml,
        ),
    ],
    infer: bool | None = typer.Option(
        True, help="Whether to run type inference on code examples."
    ),
    exec: bool | None = typer.Option(
        None, help="Whether to attempt to execute docstring code examples."
    ),
    debug: bool = False,
    no_progress: bool = typer.Option(
        False,
        "--no-progress",
        is_flag=True,
        help="Disable progress bars (useful in CI or with debuggers).",
    ),
    dry_run: bool = False,
    api: bool = True,
    examples: bool = True,
    narrative: bool = True,
    fail_early: bool = typer.Option(False, help="Override early error option."),
    fail_unseen_error: bool = typer.Option(
        False, help="Fail on any previously unseen error."
    ),
    error_on_warning: bool = typer.Option(
        True,
        "--error-on-warning/--no-error-on-warning",
        help="Exit non-zero when any diagnostic resolves to 'error' severity. "
        "Pass --no-error-on-warning for the legacy warn-and-continue behaviour.",
    ),
    only: list[str] = typer.Option(
        None,
        "--only",
        help="Restrict generation to these qualified names (repeatable).",
    ),
    upload: bool = typer.Option(
        False,
        "--upload",
        is_flag=True,
        help=(
            "After generation, upload the bundle to a viewer instance. "
            "Resolves the endpoint like `papyri upload`: --to, then "
            "default_target in ~/.papyri/config.toml, then "
            "$PAPYRI_UPLOAD_URL / $PAPYRI_UPLOAD_TOKEN, then localhost."
        ),
    ),
    to: str | None = typer.Option(
        None,
        "--to",
        help="Named upload target from ~/.papyri/config.toml (with --upload).",
    ),
    pack: bool = typer.Option(
        False,
        "--pack",
        is_flag=True,
        help="After generation, pack the bundle into a .papyri artifact in the current directory.",
    ),
) -> None:
    """
    Generate documentation IR for a given package.

    First item should be the root package to import; if subpackages need to be
    analyzed but are not accessible from the root pass them as extra arguments.

    This takes a single file and builds the IR for a single package. Building
    for multiple packages may have side effects (for example importing seaborn
    changes matplotlib defaults).
    """
    import os
    from os.path import join

    from IPython.utils.tempdir import TemporaryWorkingDirectory

    from papyri.gen import gen_main

    if to is not None and not upload:
        typer.echo("error: --to requires --upload", err=True)
        raise typer.Exit(2)

    here = os.getcwd()

    with TemporaryWorkingDirectory():
        bundle_path = gen_main(
            infer=infer,
            exec_=exec,
            target_file=join(here, file),
            debug=debug,
            dummy_progress=no_progress,
            dry_run=dry_run,
            api=api,
            examples=examples,
            narrative=narrative,
            fail_early=fail_early,
            fail_unseen_error=fail_unseen_error,
            limit_to=only,
            error_on_warning=error_on_warning,
        )

    if pack and bundle_path:
        from papyri.cli.pack import _pack_one

        _pack_one(bundle_path, None)

    if upload and bundle_path:
        from papyri.cli.upload import upload as upload_func

        upload_func([bundle_path], to=to)
