-- Maintainer-controlled settings of one bundle version.
--
-- One row per (module, version) whose settings differ from the defaults; no
-- row means all defaults. Columns are added here as settings are added.
--
-- visibility: 'listed' (default) or 'unlisted'. An unlisted version is left
-- out of the bundle list, the version picker and "latest" resolution, but
-- its pages still render (with a banner) when reached by direct URL.
--
-- The authoritative settings live in the raw archive's metadata sidecar
-- (`_raw/<pkg>/<ver>.meta.json`, RawMeta.settings), since the graph DB is a
-- derived cache rebuilt by reingest. This table mirrors them: ingest copies
-- them in, and setVersionSettings writes both.

CREATE TABLE IF NOT EXISTS version_settings (
    module     TEXT NOT NULL,
    version    TEXT NOT NULL,
    visibility TEXT NOT NULL DEFAULT 'listed' CHECK (visibility IN ('listed', 'unlisted')),
    PRIMARY KEY (module, version)
);
