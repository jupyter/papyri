"""``papyri upload`` — push a ``.papyri`` artifact, a ``.zip`` containing one, or a DocBundle directory to a viewer ingest endpoint."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

if TYPE_CHECKING:
    from papyri.bundle import Bundle

import typer


def _user_agent() -> str:
    """``papyri-upload/<version>``, from the same source as ``papyri --version``.

    ``$PAPYRI_VERSION`` overrides the version. Evaluated lazily:
    ``papyri/__init__`` imports this module before defining ``__version__``.
    """
    from papyri import __version__

    return f"papyri-upload/{os.environ.get('PAPYRI_VERSION') or __version__}"


_DEFAULT_URL = "http://localhost:4321/api/bundle"

# Timeout for the dedup pre-check GET. It is a quick metadata lookup, and the
# call fails open (any error → upload anyway), so a finite bound just stops the
# CLI hanging forever against an unresponsive host before the upload begins.
_DEDUP_TIMEOUT_S = 30

# Idle-read timeout for the streaming PUT response. The server emits NDJSON
# progress events; if no byte arrives within this window, the connection is
# stalled.  Generous enough that a large-bundle ingest (slow between phases)
# doesn't trip it prematurely.
_UPLOAD_IDLE_TIMEOUT_S = 300

# Timeout for the two small OIDC metadata requests (audience discovery, and
# GitHub's token endpoint). Both are quick JSON round-trips.
_OIDC_TIMEOUT_S = 30

# Maximum uncompressed size accepted for a .papyri member inside a .zip.
# A crafted zip could advertise a small compressed size that expands
# arbitrarily; reject before full expansion if reported or actual size exceeds
# this ceiling.
_MAX_BUNDLE_BYTES = 256 * 1024 * 1024  # 256 MiB


def _load_from_zip(path: Path) -> tuple[bytes, Bundle]:
    """Extract and load the single ``.papyri`` artifact from a zip file.

    Raises ``BundleError`` if the zip contains zero or more than one ``.papyri``
    member, or if the artifact itself is invalid.
    """
    import zipfile

    from papyri.pack import BundleError, load_artifact

    with zipfile.ZipFile(path, "r") as zf:
        papyri_members = [n for n in zf.namelist() if n.endswith(".papyri")]
        if len(papyri_members) == 0:
            raise BundleError(f"{path.name} contains no .papyri file")
        if len(papyri_members) > 1:
            names = ", ".join(papyri_members)
            raise BundleError(
                f"{path.name} contains {len(papyri_members)} .papyri files "
                f"({names}); expected exactly one"
            )
        info = zf.getinfo(papyri_members[0])
        # file_size is the uncompressed size per zip metadata (may be 0 for
        # streamed zips). When non-zero and already over the ceiling, fail
        # early before decompressing.
        if info.file_size > _MAX_BUNDLE_BYTES:
            raise BundleError(
                f"{path.name}: .papyri member is too large "
                f"({info.file_size // (1024 * 1024)} MiB; "
                f"max {_MAX_BUNDLE_BYTES // (1024 * 1024)} MiB)"
            )
        with zf.open(papyri_members[0]) as f:
            data = f.read(_MAX_BUNDLE_BYTES + 1)
        if len(data) > _MAX_BUNDLE_BYTES:
            raise BundleError(
                f"{path.name}: .papyri member expands to more than "
                f"{_MAX_BUNDLE_BYTES // (1024 * 1024)} MiB"
            )

    bundle = load_artifact(data)
    return data, bundle


def _resolve_upload_params(
    url_flag: str | None,
    token_flag: str | None,
    to: str | None,
) -> tuple[str, str | None]:
    """Return (effective_url, effective_token) applying the full resolution chain.

    Priority (highest to lowest):
    1. Explicit ``--url`` / ``--token`` CLI flags.
    2. Named target from ``--to`` (URL and token/keychain from config).
    3. ``$PAPYRI_UPLOAD_URL`` / ``$PAPYRI_UPLOAD_TOKEN`` env vars.
    4. Hardcoded default URL (``http://localhost:4321/api/bundle``).
    """
    from papyri.user_config import get_target, load_user_config

    user_cfg = load_user_config()

    # Determine which named target to use (--to takes precedence over default_target).
    effective_to = to if to is not None else user_cfg.default_target

    target_url: str | None = None
    target_token: str | None = None
    if effective_to is not None:
        target = get_target(user_cfg, effective_to)
        target_url = target.url
        target_token = target.resolve_token(effective_to)

    effective_url = (
        url_flag or target_url or os.environ.get("PAPYRI_UPLOAD_URL") or _DEFAULT_URL
    )
    effective_token = (
        token_flag or target_token or os.environ.get("PAPYRI_UPLOAD_TOKEN")
    )

    return effective_url, effective_token


def _oidc_audience(url: str) -> str:
    """Return the OIDC audience the viewer at ``url`` expects.

    An OIDC ID token is bound to an audience, and the viewer only accepts
    tokens carrying its own — that binding is what stops a token minted for
    another service being replayed at papyri. The viewer publishes the value at
    ``/api/oidc/audience``; ``$PAPYRI_OIDC_AUDIENCE`` overrides it, and the
    upload origin is the fallback when the endpoint is unreachable (an older
    viewer, say), which is also that endpoint's own default.
    """
    override = os.environ.get("PAPYRI_OIDC_AUDIENCE")
    if override:
        return override

    parsed = urllib.parse.urlsplit(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    req = urllib.request.Request(
        f"{origin}/api/oidc/audience",
        method="GET",
        headers={
            "Accept": "application/json",
            "User-Agent": _user_agent(),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=_OIDC_TIMEOUT_S) as resp:
            audience = json.loads(resp.read()).get("audience")
        if isinstance(audience, str) and audience:
            return audience
    except Exception:
        pass
    return origin


def _github_oidc_token(audience: str) -> str:
    """Mint a GitHub Actions OIDC ID token for ``audience``.

    Only works inside a GitHub Actions job that declares
    ``permissions: id-token: write`` — that is what makes GitHub inject
    ``ACTIONS_ID_TOKEN_REQUEST_URL`` / ``ACTIONS_ID_TOKEN_REQUEST_TOKEN`` into
    the environment. Raises ``RuntimeError`` when they are absent or the
    request fails.
    """
    request_url = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL")
    request_token = os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN")
    if not request_url or not request_token:
        raise RuntimeError(
            "no GitHub Actions OIDC token available: "
            "ACTIONS_ID_TOKEN_REQUEST_URL/ACTIONS_ID_TOKEN_REQUEST_TOKEN are unset. "
            "Inside a workflow, add `permissions:\n  id-token: write` to the job."
        )

    separator = "&" if urllib.parse.urlsplit(request_url).query else "?"
    # safe="" so a URL-shaped audience (the usual case) is fully encoded — its
    # slashes and colon must not read as query structure.
    token_url = (
        f"{request_url}{separator}audience={urllib.parse.quote(audience, safe='')}"
    )
    req = urllib.request.Request(
        token_url,
        method="GET",
        headers={
            "Authorization": f"Bearer {request_token}",
            "Accept": "application/json; api-version=2.0",
            "User-Agent": _user_agent(),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=_OIDC_TIMEOUT_S) as resp:
            value = json.loads(resp.read()).get("value")
    except Exception as exc:
        raise RuntimeError(
            f"could not obtain a GitHub Actions OIDC token: {exc}"
        ) from exc
    if not isinstance(value, str) or not value:
        raise RuntimeError("GitHub returned an empty OIDC token")
    return value


def _bundle_already_uploaded(
    url: str, pkg: str, version: str, bundle_hash: str, token: str | None
) -> bool:
    """Ask the viewer whether it already holds this exact bundle.

    Sends ``GET <url>?module=&version=&hash=`` and returns the server's
    ``exists`` flag. Fails open: any network/parse error (or an older viewer
    that doesn't implement the check) returns ``False`` so the caller uploads
    anyway — the dedup check must never block a legitimate upload.
    """
    query = urllib.parse.urlencode(
        {"module": pkg, "version": version, "hash": bundle_hash}
    )
    parsed = urllib.parse.urlsplit(url)
    check_url = urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, parsed.path, query, "")
    )
    headers = {"User-Agent": _user_agent()}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(check_url, method="GET", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=_DEDUP_TIMEOUT_S) as resp:
            body = json.loads(resp.read())
        return bool(body.get("exists"))
    except Exception:
        return False


def upload(
    paths: Annotated[
        list[Path],
        typer.Argument(
            help=(
                "Paths to upload. Each path is a ``.papyri`` artifact "
                "(produced by ``papyri pack``), a ``.zip`` file containing "
                "exactly one ``.papyri`` artifact, or a DocBundle directory "
                "(packed on the fly, output unchanged from ``papyri gen``)."
            ),
        ),
    ],
    to: Annotated[
        str | None,
        typer.Option(
            "--to",
            help=(
                "Named upload target defined in ~/.papyri/config.toml "
                "(e.g. 'staging', 'production').  "
                "Overrides $PAPYRI_UPLOAD_URL / $PAPYRI_UPLOAD_TOKEN.  "
                "Explicit --url / --token flags override --to."
            ),
        ),
    ] = None,
    url: Annotated[
        str | None,
        typer.Option(
            "--url",
            "-u",
            help=(
                "URL of the viewer ingest endpoint.  "
                "Overrides --to and $PAPYRI_UPLOAD_URL.  "
                "Defaults to the target set by --to (or default_target in "
                "~/.papyri/config.toml), then $PAPYRI_UPLOAD_URL, "
                "then http://localhost:4321/api/bundle."
            ),
        ),
    ] = None,
    token: Annotated[
        str | None,
        typer.Option(
            "--token",
            "-t",
            help=(
                "Bearer token for /api/bundle authentication.  "
                "Overrides --to and $PAPYRI_UPLOAD_TOKEN.  "
                "Defaults to the target set by --to (or default_target), "
                "then $PAPYRI_UPLOAD_TOKEN.  "
                "Omit when the viewer has no token configured (local dev)."
            ),
        ),
    ] = None,
    oidc: Annotated[
        bool | None,
        typer.Option(
            "--oidc/--no-oidc",
            help=(
                "Authenticate with a GitHub Actions OIDC token (trusted "
                "publishing) instead of a stored bearer token.  "
                "Default: automatic — used when no token is configured and the "
                "run is inside GitHub Actions with `id-token: write`.  "
                "--oidc requires it (and overrides any token); --no-oidc "
                "disables it."
            ),
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Show per-step packing progress when building a bundle on the fly.",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            "-f",
            help=(
                "Upload even when the viewer already holds an identical bundle. "
                "By default a SHA-256 of the artifact is checked against the "
                "server first and matching bundles are skipped."
            ),
        ),
    ] = False,
) -> None:
    """
    Send each ``.papyri`` artifact (or pack a DocBundle directory on the
    fly) to the viewer ingest endpoint.

    Accepted input forms:

    - ``.papyri`` file: loaded directly.
    - ``.zip`` file: must contain exactly one ``.papyri`` member; that
      member is extracted and uploaded.  The zip is validated before the
      network request is made.
    - DocBundle directory: passed through ``papyri.pack.make_artifact_from_dir``
      so the bytes on the wire are identical to what ``papyri pack`` would
      produce — same validation, same byte-reproducibility guarantees.

    The viewer's ``/api/bundle`` endpoint runs the full ingest pipeline
    server-side; this is the canonical way to ship a bundle into the
    cross-linked graph.

    **Named targets** (recommended for repeated use)::

        # ~/.papyri/config.toml
        [upload.targets.staging]
        url = "https://staging.example.com/api/bundle"
        token = "my-token"

        [upload.targets.production]
        url = "https://docs.example.com/api/bundle"
        keychain = true   # token stored in system keychain

    Then: ``papyri upload --to staging mybundle.papyri``

    For keychain targets, store the token once with::

        python -m keyring set papyri production

    **Token resolution order**: ``--token`` flag > ``--to`` target
    (config file or keychain) > ``$PAPYRI_UPLOAD_TOKEN`` env var.

    **URL resolution order**: ``--url`` flag > ``--to`` target > ``$PAPYRI_UPLOAD_URL``
    env var > ``http://localhost:4321/api/bundle``.

    **Trusted publishing (GitHub Actions)**: inside a workflow job that grants
    ``permissions: id-token: write``, and with no token configured, the upload
    authenticates with a short-lived GitHub OIDC token instead.  The viewer
    verifies GitHub's signature and matches the repository + workflow against
    the project's registered trusted publishers, so no secret is stored
    anywhere — which is also why this is the only path that works for a
    workflow triggered by a fork pull request.  ``--oidc`` requires that path;
    ``--no-oidc`` disables it.

    Deduplication: before each upload the SHA-256 of the artifact is checked
    against the viewer (a ``GET`` to the same endpoint).  When the server
    already holds an identical bundle for that ``(module, version)`` the
    upload is skipped.  Pass ``--force`` to upload regardless.
    """
    import hashlib
    import time

    from papyri.pack import BundleError, load_artifact, make_artifact_from_dir

    try:
        effective_url, effective_token = _resolve_upload_params(url, token, to)
    except (KeyError, ValueError, RuntimeError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc

    # Trusted publishing. `--oidc` demands an OIDC token (and supersedes any
    # configured bearer token); with no flag we mint one only when nothing else
    # authenticates us and we are demonstrably inside a GitHub Actions job that
    # asked for `id-token: write` — that combination is unambiguous, and it is
    # the only credential a fork-PR workflow can get at all.
    in_actions = bool(
        os.environ.get("ACTIONS_ID_TOKEN_REQUEST_URL")
        and os.environ.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN")
    )
    if oidc or (oidc is None and effective_token is None and in_actions):
        try:
            audience = _oidc_audience(effective_url)
            effective_token = _github_oidc_token(audience)
            typer.echo(
                f"using a GitHub Actions OIDC token (audience {audience})", err=True
            )
        except RuntimeError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc

    ok = True
    total = len(paths)
    width = len(str(total))
    for i, path in enumerate(paths, start=1):
        path = path.expanduser().resolve()
        prefix = f"[{i:>{width}}/{total}]"

        log = (
            (lambda msg, _p=prefix: typer.echo(f"{_p} {msg}", err=True))
            if verbose
            else None
        )
        try:
            if path.is_file() and path.suffix == ".papyri":
                typer.echo(f"{prefix} loading {path.name} …", err=True)
                data = path.read_bytes()
                bundle = load_artifact(data)
                pkg, version = bundle.module, bundle.version
            elif path.is_file() and path.suffix == ".zip":
                typer.echo(f"{prefix} inspecting {path.name} …", err=True)
                data, bundle = _load_from_zip(path)
                pkg, version = bundle.module, bundle.version
            elif path.is_dir():
                typer.echo(f"{prefix} packing {path.name} …", err=True)
                data, bundle = make_artifact_from_dir(path, log=log)
                pkg, version = bundle.module, bundle.version
            else:
                typer.echo(
                    f"{prefix} error: {path} is not a .papyri file, a .zip file, or a directory",
                    err=True,
                )
                ok = False
                continue
        except BundleError as exc:
            typer.echo(f"{prefix} error: {exc}", err=True)
            ok = False
            continue
        except Exception as exc:
            typer.echo(f"{prefix} error: failed to load {path}: {exc}", err=True)
            ok = False
            continue

        # Dedup: the artifact is byte-reproducible, so its SHA-256 identifies
        # the exact content. Ask the viewer whether it already holds this hash
        # for (pkg, version) and skip the upload when it does. --force bypasses.
        bundle_hash = hashlib.sha256(data).hexdigest()
        if not force and _bundle_already_uploaded(
            effective_url, pkg, version, bundle_hash, effective_token
        ):
            typer.echo(
                f"{prefix} skipping {pkg} {version}: already uploaded "
                f"(sha256 {bundle_hash[:12]}…)",
                err=True,
            )
            continue

        size_mb = len(data) / (1024 * 1024)
        typer.echo(
            f"{prefix} uploading {pkg} {version} ({size_mb:.2f} MiB) → {effective_url}",
            err=True,
        )

        # User-Agent: some reverse proxies / WAFs reject urllib's default
        # `Python-urllib/3.x` UA before the request reaches the viewer.
        # Send a real identifier.
        # Origin: Astro's CSRF protection (`security.checkOrigin`, on by
        # default in Astro 6+) blocks PUTs whose Origin doesn't match the
        # request host with "Cross-site PUT form submissions are forbidden".
        # `/api/bundle` is meant for cross-origin CLI use, so we set Origin
        # to the upload URL's own scheme+host to satisfy the check.
        parsed = urllib.parse.urlsplit(effective_url)
        headers: dict[str, str] = {
            "Content-Type": "application/gzip",
            "User-Agent": _user_agent(),
            "Origin": f"{parsed.scheme}://{parsed.netloc}",
        }
        if effective_token:
            headers["Authorization"] = f"Bearer {effective_token}"
        req = urllib.request.Request(
            effective_url, data=data, method="PUT", headers=headers
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=_UPLOAD_IDLE_TIMEOUT_S) as resp:
                # The server streams NDJSON: one JSON event per line.
                # Read line-by-line so progress events surface in real
                # time on the terminal — important when the server would
                # otherwise look hung for tens of seconds.
                final: dict[str, object] | None = None
                err_msg: str | None = None
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError as e:
                        err_msg = f"unparseable server response: {e}"
                        break
                    kind = event.get("event")
                    elapsed = event.get("elapsed_s")
                    since = event.get("since_last_ms")
                    # Server may decorate every event with timing fields
                    # (elapsed_s seconds since the stream opened, since_last_ms
                    # since the previous event). Render them when present so
                    # the client shows live progress in real time.
                    suffix = ""
                    if elapsed is not None and since is not None:
                        suffix = f" [t={elapsed}s Δ={since}ms]"
                    if kind == "start":
                        typer.echo(
                            f"{prefix} server: starting ingest of "
                            f"{event.get('pkg')} {event.get('version')}{suffix}",
                            err=True,
                        )
                    elif kind == "progress":
                        typer.echo(
                            f"{prefix} {event.get('phase')}: "
                            f"{event.get('done')}/{event.get('total')}{suffix}",
                            err=True,
                        )
                    elif kind == "done":
                        final = event
                    elif kind == "error":
                        err_msg = str(event.get("error", "ingest failed"))
                    # Unknown event kinds: ignore forward-compatibly.
            elapsed = time.monotonic() - t0
            if err_msg is not None:
                typer.echo(f"{prefix} error: {err_msg}", err=True)
                ok = False
            elif final is None:
                typer.echo(
                    f"{prefix} error: server stream closed without a "
                    "done or error event",
                    err=True,
                )
                ok = False
            else:
                typer.echo(
                    f"{prefix} ok: {final.get('pkg')} {final.get('version')} "
                    f"ingested in {elapsed:.1f}s",
                    err=True,
                )
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            try:
                body = json.loads(raw)
                msg = body.get("error", raw.decode(errors="replace"))
            except Exception:
                msg = raw.decode(errors="replace")
            typer.echo(f"{prefix} error (HTTP {exc.code}): {msg}", err=True)
            ok = False
        except TimeoutError:
            typer.echo(
                f"{prefix} error: no data from server for "
                f"{_UPLOAD_IDLE_TIMEOUT_S}s; connection timed out",
                err=True,
            )
            ok = False
        except urllib.error.URLError as exc:
            typer.echo(f"{prefix} error: {exc.reason}", err=True)
            ok = False

    if not ok:
        raise typer.Exit(1)
