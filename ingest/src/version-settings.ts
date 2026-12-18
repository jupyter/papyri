/**
 * Maintainer-controlled settings of one bundle version (visibility today;
 * room for more, e.g. a maintainer notice shown on the version's pages).
 *
 * Settings are written to the raw archive's metadata first (authoritative, so
 * they survive a reingest), then mirrored into the graph DB's
 * `version_settings` table, which is what readers query.
 */
import type { GraphDb } from "./graph-db.js";
import type { RawStore } from "./raw-store.js";

export type Visibility = "listed" | "unlisted";

export interface VersionSettings {
  /** `unlisted`: reachable by direct URL only, never listed or "latest". */
  visibility: Visibility;
}

export const DEFAULT_VERSION_SETTINGS: VersionSettings = { visibility: "listed" };

/** Mirror `settings` into `version_settings` (no row when all defaults). */
export async function writeVersionSettingsRow(
  graphDb: GraphDb,
  pkg: string,
  ver: string,
  settings: VersionSettings,
): Promise<void> {
  if (settings.visibility === DEFAULT_VERSION_SETTINGS.visibility) {
    await graphDb.run("DELETE FROM version_settings WHERE module = ? AND version = ?", [pkg, ver]);
    return;
  }
  await graphDb.run(
    "INSERT INTO version_settings(module, version, visibility) VALUES (?, ?, ?)" +
      " ON CONFLICT(module, version) DO UPDATE SET visibility=excluded.visibility",
    [pkg, ver, settings.visibility],
  );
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
  await writeVersionSettingsRow(graphDb, pkg, ver, settings);
  return true;
}
