FROM node:22-slim
WORKDIR /app

COPY package.json pnpm-workspace.yaml pnpm-lock.yaml ./
COPY ingest/package.json ./ingest/
COPY viewer/package.json ./viewer/

# pnpm version comes from the root package.json "packageManager" field — the
# single source of truth shared with CI (pnpm/action-setup reads it too).
# `corepack install` provisions exactly that version (no interactive prompt).
RUN corepack enable && corepack install

RUN pnpm --filter papyri-ingest install --frozen-lockfile
COPY ingest/ ./ingest/
RUN pnpm --filter papyri-ingest build

RUN pnpm install --frozen-lockfile

COPY viewer/ ./viewer/

# PAPYRI_SITE is the canonical external URL (e.g. https://docs.example.com).
# It must be supplied at build time because Astro bakes `site` into the
# bundle for CSRF origin checks. Leave empty for localhost/direct access.
ARG PAPYRI_SITE=""
ENV PAPYRI_SITE=${PAPYRI_SITE}
RUN pnpm --filter papyri-viewer build

ENV HOST=0.0.0.0
ENV PORT=4321
# Everything that must survive a container recreate lives on the /data volume
# (docker-compose.yaml mounts `papyri-data:/data`): the bundle store and graph
# DB under PAPYRI_INGEST_DIR, and the auth DB (users, sessions, project
# memberships, minted upload tokens). Without PAPYRI_AUTH_DB the auth DB
# would fall back to ~/.papyri/auth.db in the container's writable layer and
# be wiped on every rebuild.
ENV PAPYRI_INGEST_DIR=/data
ENV PAPYRI_AUTH_DB=/data/auth.db

EXPOSE 4321

CMD ["node", "viewer/dist/server/entry.mjs"]
