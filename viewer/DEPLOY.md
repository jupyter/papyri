# Deploying the viewer

The viewer runs as a long-running **Node.js process** under
`@astrojs/node` (`output: "server"`). `pnpm build` emits a standalone
server at `viewer/dist/server/entry.mjs` plus prerendered static assets
under `viewer/dist/client/`. Deploy target: a VPS (or any host that can
run a Node process behind a reverse proxy).

```sh
cd viewer
pnpm install --frozen-lockfile
pnpm build
node ./dist/server/entry.mjs   # or: pnpm serve
```

The server listens on port `4321` by default. Put a reverse proxy
(Nginx / Caddy) in front of it for TLS and host routing, and set
`PAPYRI_SITE` to the external origin (see below).

> **Static-only deploys.** `dist/client/` is a self-contained static
> tree (HTML, CSS, JS, assets) and can be served from any static host.
> The `prerender = false` routes under `/api/*` are not reachable from a
> static-only deploy — they require the Node server. The viewer is built
> for the long-running Node process; static export is a degraded mode.

## Authentication

The viewer has **two independent auth mechanisms**:

1. **Admin login** — a user/password + session-cookie gate over the admin
   panel and its expensive/destructive API routes (see "Admin login" below).
2. **Bundle upload token** — a bearer token over `PUT /api/bundle`, the
   ingest endpoint hit by `papyri upload` (see "Bundle upload token" below).

They are separate on purpose: a CI uploader holds only the upload token and
never a login, while a human admin logs in with a password and never needs
the upload token.

## Admin login (users & sessions)

Accounts and login sessions live in their own SQLite database
(`PAPYRI_AUTH_DB`, default `~/.papyri/auth.db`) — kept apart from the graph
store so clearing or re-ingesting the cache never drops accounts. Passwords
are hashed with Argon2id; sessions are random tokens stored server-side with
a creation time and a 7-day expiry, so logout and account deletion revoke
them immediately and expired tokens are rejected.

Gated routes redirect to `/login` (pages) or return `403` (API). Browsing
documentation needs no account; only the admin panel, the node/IR-stats
explorers, account management (`/api/users`), and the destructive
graph/reingest endpoints require a session.

### Seeding the first admin

The store starts empty and **login fails closed** — there is no built-in
default account. Seed the first admin from the environment on first start
(it is created only when no users exist):

```sh
export PAPYRI_USERNAME=alice
export PAPYRI_PASSWORD='a-strong-password'   # min 8 characters
# export HOST=127.0.0.1  # if conda-activate
pnpm serve
```

The server logs `seeded initial admin user "alice" from environment` once.
After that, add or remove further accounts from the **Users** section of the
admin panel (`/admin`) — the env vars are only a bootstrap, not a live
credential check, and changing them later has no effect once a user exists.

If neither variable is set and demo seeding is off (the default for a
production build), every login is rejected and the server logs a warning
explaining why. To recover a locked-out instance, set
`PAPYRI_USERNAME`/`PAPYRI_PASSWORD` and restart with an empty auth DB (delete
`~/.papyri/auth.db`).

### Local development demo account

For local `pnpm dev` you usually don't want to set credentials at all. When
the auth store is empty and no `PAPYRI_USERNAME`/`PAPYRI_PASSWORD` is set, the
dev server seeds a throwaway demo admin:

```
admin / password
```

The login page shows this hint, and the server logs the credentials loudly on
startup. This happens **only in dev mode** (`astro dev`); a production build
(`pnpm build` + `pnpm serve`) never seeds it unless you opt in.

Control it explicitly with `PAPYRI_DEV_SEED`:

| `PAPYRI_DEV_SEED` | Effect                                                        |
| ----------------- | ------------------------------------------------------------- |
| _unset_           | Default: demo admin in dev (`astro dev`), nothing in a build. |
| `1` / `true`      | Force-seed the demo admin even from a production build.       |
| `0` / `false`     | Disable demo seeding even under `pnpm dev` (fail closed).     |

Real `PAPYRI_USERNAME`/`PAPYRI_PASSWORD` credentials always take priority over
the demo account.

## Bundle upload token

`PUT /api/bundle` is the **only endpoint that mutates state** (the graph
DB and blob store). All other routes are read-only. A simple
bearer-token guard protects it; the check is opt-in so local development
needs no configuration.

### How it works

The viewer reads `PAPYRI_UPLOAD_TOKEN` from the environment at request
time.

- **Token present**: every `PUT /api/bundle` must carry
  `Authorization: Bearer <token>`. Any other value — or a missing header —
  gets a `401 Unauthorized` response.
- **Token absent**: the check is skipped entirely. No auth is required.
  This is the safe default for local `pnpm dev` / `pnpm serve` sessions.

On the server, set the variable before starting the process (e.g. via
the service manager's environment file, a `systemd` unit, or the shell):

```sh
export PAPYRI_UPLOAD_TOKEN=your-secret-here
pnpm serve
```

### Configuring `papyri upload`

Pass the same token to the client via environment variable or flag:

```sh
# Recommended: set once in the shell / CI secret store.
export PAPYRI_UPLOAD_TOKEN=your-secret-here
export PAPYRI_UPLOAD_URL=https://docs.example.com/api/bundle

papyri upload ~/.papyri/data/numpy_2.3.5/

# Or pass inline (takes precedence over env var):
papyri upload --token your-secret-here \
              --url https://docs.example.com/api/bundle \
              ~/.papyri/data/numpy_2.3.5/
```

In CI, store the token as a repository secret and inject it as
`PAPYRI_UPLOAD_TOKEN` in the workflow environment.

## Trusted publishing from GitHub Actions (OIDC)

A workflow can upload **without any stored secret**: it asks GitHub for a
short-lived OIDC ID token, and the viewer verifies GitHub's signature and
matches the token's claims against the workflows a project has registered
as trusted publishers (PyPI's trusted-publisher model). This is the only
upload path available to a workflow triggered by a **fork pull request** —
repository secrets are not exposed there, so a bearer token silently fails
on the most common contribution flow.

### Server configuration

Set the audience the deployment expects in an OIDC token:

```sh
export PAPYRI_OIDC_AUDIENCE=https://docs.example.com   # or any fixed string
```

`PAPYRI_SITE` is used when `PAPYRI_OIDC_AUDIENCE` is unset. If neither is
set, the viewer falls back to the request's own origin and logs a warning:
that origin comes from a client-controlled `Host` header, so a real
deployment must set one of the two — audience binding is what stops a token
minted for another service being replayed here.

Clients discover the value at `GET /api/oidc/audience` (public).

### Registering a publisher

On `/settings` → **Trusted publishers**, a project member (or an admin)
registers, per project:

| Field           | Example                | Meaning                                        |
| --------------- | ---------------------- | ---------------------------------------------- |
| Repository      | `numpy/numpy`          | `owner/repo` the workflow runs in               |
| Workflow file   | `docs.yml`             | stored as `.github/workflows/docs.yml`          |
| Environment     | `publish-docs` (opt.)  | GitHub Environment the job must declare         |

Rules the viewer enforces on top of the signature check:

- the workflow named by `job_workflow_ref` must live in the repository
  itself — a job running inside another repository's **reusable workflow**
  is refused;
- a publisher with an environment matches only runs declaring it; without
  one, any run of that workflow matches (so on a public repo the trust
  covers every branch and every fork PR of it — use an environment when
  that is too wide);
- the repository owner's numeric id is pinned on first use and required to
  match afterwards, so releasing an org name does not hand the trust to
  whoever registers it next;
- a match authorizes exactly the projects that have a publisher row for that
  workflow. One workflow may be registered for several projects (a workflow
  that builds many libraries registers one row per project); there is no
  wildcard, so it can never upload a project nobody listed it for.

### Workflow snippet

```yaml
jobs:
  docs:
    runs-on: ubuntu-latest
    permissions:
      id-token: write # required: without it, no OIDC token is issued
    steps:
      - uses: actions/checkout@v4
      - run: pip install papyri .
      - run: papyri gen papyri.toml
      - run: papyri upload --oidc --url https://docs.example.com/api/bundle ~/.papyri/data/*
```

`papyri upload` uses OIDC automatically when no token is configured and the
job has `id-token: write`; `--oidc` requires it (and fails loudly if it is
unavailable), `--no-oidc` disables it.

## Storage model

The viewer's state lives on the server's local filesystem and a SQLite
database, both under `~/.papyri/ingest/` (override with
`PAPYRI_INGEST_DIR` / `PAPYRI_INGEST_DB`):

| Artifact                               | Where it lives                       |
| -------------------------------------- | ------------------------------------ |
| Per-bundle IR (decoded CBOR blobs)     | `<PAPYRI_INGEST_DIR>/<pkg>/<ver>/`   |
| Raw bundle archive (`.papyri.gz`)      | `<PAPYRI_INGEST_DIR>/_raw/<pkg>/`    |
| Graph DB (`papyri.db`, SQLite)         | `<PAPYRI_INGEST_DIR>/papyri.db`      |
| Auth DB (`auth.db`, SQLite)            | `PAPYRI_AUTH_DB` (`~/.papyri/auth.db`) |
| Rendered HTML + static assets          | `viewer/dist/client/`                |

The raw `.papyri.gz` archive is the only authoritative IR; everything in
the blob store and graph DB is a derived cache, rebuildable from the raw
archive via `POST /api/reingest`. The auth DB (users, sessions, project
memberships, minted `papyri_pat_` upload tokens) is **not** rebuildable and
must sit on durable storage.

### Docker

`viewer/Dockerfile` puts all persistent state on the `/data` volume that
`docker-compose.yaml` mounts (`papyri-data:/data`):
`PAPYRI_INGEST_DIR=/data` and `PAPYRI_AUTH_DB=/data/auth.db`. If you run
the image some other way, mount a volume at `/data` or every container
recreate wipes the accounts.

**Upgrading a deployment built before `PAPYRI_AUTH_DB` was set.** Older
images left the auth DB at `/root/.papyri/auth.db` in the container's
writable layer, which the next `docker compose up --build` discards. Copy it
onto the volume *before* rebuilding, while the old container is still
running (this uses SQLite's online backup, so it is safe against the live
WAL-mode database):

```sh
docker compose exec -w /app/viewer viewer node -e \
  "new (require('better-sqlite3'))('/root/.papyri/auth.db', {fileMustExist: true}).backup('/data/auth.db').then(() => console.log('copied'))"
docker compose up -d --build
```

If the old container is already gone, so are its accounts: re-seed the
first admin with `PAPYRI_USERNAME` / `PAPYRI_PASSWORD` (see above) and have
users mint new upload tokens.

## Origin / reverse-proxy configuration

When the viewer sits behind a reverse proxy whose external hostname
differs from the container's internal host, set `PAPYRI_SITE` to the
canonical external origin (e.g. `https://docs.example.com`). Astro uses
it for canonical URL generation. (CSRF origin checks are disabled —
mutating endpoints carry their own bearer-token / session-cookie checks;
see `astro.config.mjs`.)

## Split deployment (docs + admin)

The same image can run as two processes on two hosts, selected by
`PAPYRI_ROLE` (logic in `src/shared/lib/role.ts`, compose file
`docker-compose.split.yaml`). Which role serves a route is the folder its
file lives in: `src/docs/routes` (docs), `src/console/*/routes` (admin),
`src/shared/routes` (both), `src/local/routes` (single process only); see
`src/shared/lib/route-areas.ts`.

| Role | Serves | Storage |
|---|---|---|
| `docs` | Bundle index, bundle/API/doc/example pages, images, assets, `search.json`, `bundles.json`, `raw.json`, diff, the per-bundle node browser | Graph DB opened **read-only**; never opens the auth DB |
| `admin` | `/login`, `/home` (where the admin host's `/` redirects), `/settings`, `/projects/*`, `/admin/*`, every `/api/auth`, `/api/account`, `/api/oidc`, `PUT /api/bundle`, reingest/clear/delete, the admin-only corpus tools `/nodes` and `/ir-stats` (escaped values and counts, no rendered IR), and `…/<ver>/{validate,backref-validate}` | Owns both DBs: creates them, applies migrations |
| `all` (unset) | Everything, as a single process | — |

Full-text search (`/text-search`, `…/<ver>/text-search`, and their JSON
endpoints) walks every blob per query, so neither split role serves it
(404); only a single `all` process does, until it is backed by a
precomputed index.

Both split roles need `PAPYRI_DOCS_ORIGIN` and `PAPYRI_ADMIN_ORIGIN`; the
process refuses to serve if either is missing or they are equal. A GET for
a route the other role owns is redirected (302) to the other origin, so
relative links keep working across hosts; any other method gets 404.
`/_astro`, `/_server-islands` and `/api/health.json` are served by both.

What each role guarantees:

- **docs is anonymous and cacheable.** It never reads the session cookie
  (the header shows an "Account" link to the admin host instead of the user
  menu), so every visitor gets the same bytes. Successful responses that set
  no `Cache-Control` of their own get
  `public, max-age=60, s-maxage=300, stale-while-revalidate=3600`
  (override with `PAPYRI_DOCS_CACHE_CONTROL`). Nothing purges a proxy on
  upload, so keep TTLs short: a re-upload of a version, or a new version
  behind `latest`, changes a URL's content in place.
- **admin refuses cross-origin writes.** A non-GET request whose `Origin`
  is not `PAPYRI_ADMIN_ORIGIN` gets 403, as does one with no `Origin` that
  carries the session cookie. On a subdomain split (`admin.example.org`
  next to `example.org`) the two hosts are same-site, so `SameSite=Strict`
  alone would not stop a script on a docs page from POSTing to the admin
  API, or from logging the visitor into another account. Requests with an
  `Authorization` header (`papyri upload`) are exempt. The cookie stays
  host-only (no `Domain=`), so the docs host never receives it. A separate
  registrable domain for admin removes the same-site relationship
  altogether.
- **The admin process owns the schema.** `GET /api/health.json` opens the
  backends, so on admin it creates and migrates the graph DB, and on docs
  it fails (503) until admin has. The compose file starts docs (service `viewer`) only once
  admin is healthy.

Both processes must share one filesystem on **one host** (a Docker volume,
not NFS): SQLite WAL mode relies on shared memory between them. The docs
process needs write access to the volume too (its read-only connection may
create the `-wal` / `-shm` files), so do not mount `/data` read-only, and
run both containers as the same user. Ingest replaces each blob atomically,
but not all of them at once: during an ingest of a version that is already
live, a docs request can get a new page next to old ones; with a proxy in
front, such a page can stay cached for one TTL.

Run a single `admin` process: it serialises writes to the same bundle version
in memory, which a second one would not see.

Things that change when moving an existing single-host deployment to a
split:

- `PAPYRI_SITE` is ignored at runtime by both split roles: each process
  uses its own role origin (`siteOrigin()`), so passkeys bind to the admin
  host and the OIDC audience defaults to the admin origin. Passkeys registered on the old
  single host do not work on a new admin hostname; re-register them. Set
  `PAPYRI_OIDC_AUDIENCE` explicitly if you want the audience to stay the
  same.
- `papyri upload` must point at the admin host
  (`PAPYRI_UPLOAD_URL=https://admin.example.org/api/bundle`), including the
  `PAPYRI_UPLOAD_URL` repository variable used by CI workflows.

Local two-process run against one store:

```sh
cd viewer && pnpm build
export PAPYRI_DOCS_ORIGIN=http://localhost:4321 PAPYRI_ADMIN_ORIGIN=http://localhost:4322
PAPYRI_ROLE=admin PORT=4322 node dist/server/entry.mjs &
PAPYRI_ROLE=docs  PORT=4321 node dist/server/entry.mjs &
```

## Populating content

```sh
papyri gen examples/papyri.toml --no-infer      # → ~/.papyri/data/<pkg>_<ver>/
papyri upload ~/.papyri/data/<pkg>_<ver>/        # → PUT /api/bundle, ingested server-side
```

`PUT /api/bundle` runs the full TypeScript ingest pipeline in-process and
updates the cross-link graph, so cross-refs and back-refs work
immediately without restarting the server. To re-derive the store from
the raw archives (e.g. after an IR change), call `POST /api/reingest`.
