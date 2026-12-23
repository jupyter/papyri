/**
 * Maintainer-controlled settings of one bundle version (visibility today;
 * room for more, e.g. a maintainer notice shown on the version's pages).
 *
 * Settings are written to the raw archive's metadata first (authoritative, so
 * they survive a reingest), then mirrored into the graph DB's
 * `version_settings` table, which is what readers query.
 */
import type { BatchStmt, GraphDb } from "./graph-db.js";
import type { RawStore } from "./raw-store.js";

export type Visibility = "listed" | "unlisted";

export interface VersionSettings {
  /** `unlisted`: reachable by direct URL only, never listed or "latest". */
  visibility: Visibility;
}

export const DEFAULT_VERSION_SETTINGS: VersionSettings = { visibility: "listed" };

/**
 * The statement that mirrors `settings` into `version_settings` (no row when
 * all defaults).
 */
export function versionSettingsStmt(
  pkg: string,
  ver: string,
  settings: VersionSettings,
): BatchStmt {
  if (settings.visibility === DEFAULT_VERSION_SETTINGS.visibility) {
    return {
      sql: "DELETE FROM version_settings WHERE module = ? AND version = ?",
      params: [pkg, ver],
    };
  }
  return {
    sql:
      "INSERT INTO version_settings(module, version, visibility) VALUES (?, ?, ?)" +
      " ON CONFLICT(module, version) DO UPDATE SET visibility=excluded.visibility",
    params: [pkg, ver, settings.visibility],
  };
}

/**
 * Set the settings of one archived version. Returns false, changing nothing,
 * when the version is not in the raw archive: without an archived copy the
 * settings could not survive a reingest.
 */
export async function setVersionSettings(
  backends: { graphDb: GraphDb; rawStore: RawStore },
  pkg: string,
  ver: string,
  settings: VersionSettings,
): Promise<boolean> {
  const { graphDb, rawStore } = backends;
  if (!(await rawStore.setSettings(pkg, ver, settings))) return false;
  await graphDb.batch([versionSettingsStmt(pkg, ver, settings)]);
  return true;
}
