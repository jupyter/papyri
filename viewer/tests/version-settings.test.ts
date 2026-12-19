// Per-version maintainer settings (visibility): stored in the raw archive's
// metadata, mirrored into version_settings, kept across a re-upload and a
// reingest; an unlisted version stays out of listings and "latest".
import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { gunzipSync } from "node:zlib";
import path from "node:path";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import Database from "better-sqlite3";
import {
  applyMigrations,
  decode,
  FsBlobStore,
  FsRawStore,
  Ingester,
  setVersionSettings,
  SqliteGraphDb,
} from "papyri-ingest";
import { listBundlesFromDb, listIngestedPackages } from "../src/shared/lib/ir-reader.ts";
import { getVersionStatus } from "../src/shared/lib/version-utils.ts";

const fixture = path.resolve(import.meta.dirname, "fixtures", "papyri-0.0.10.papyri");
const dir = mkdtempSync(path.join(tmpdir(), "papyri-settings-"));
const db = new Database(path.join(dir, "papyri.db"));
const graphDb = new SqliteGraphDb(db as never);
const blobStore = new FsBlobStore(dir);
const rawStore = new FsRawStore(dir);
const backends = { graphDb, blobStore, rawStore };
const compressed = readFileSync(fixture);

async function ingest(): Promise<void> {
  const bundle = decode<Parameters<Ingester["ingestBundle"]>[0]>(gunzipSync(compressed));
  const settings = (await rawStore.getMeta("papyri", "0.0.10"))?.settings;
  await new Ingester({ backends }).ingestBundle(
    bundle,
    compressed.byteLength,
    undefined,
    undefined,
    settings
  );
}

beforeAll(async () => {
  const sentinel = import.meta.resolve("papyri-ingest/migrations/0001_init.sql");
  applyMigrations(db as never, dirname(fileURLToPath(sentinel)));
  await rawStore.put("papyri", "0.0.10", compressed);
  await ingest();
});

afterAll(() => {
  db.close();
  rmSync(dir, { recursive: true, force: true });
});

describe("version settings", () => {
  it("starts listed", async () => {
    expect((await listIngestedPackages(graphDb)).map((p) => p.pkg)).toContain("papyri");
    expect((await getVersionStatus(graphDb, "papyri", "0.0.10")).kind).toBe("latest");
  });

  it("refuses a version that is not archived", async () => {
    expect(await setVersionSettings(backends, "papyri", "9.9.9", { visibility: "unlisted" })).toBe(false);
  });

  it("unlists a version but keeps it in the bundles table", async () => {
    expect(
      await setVersionSettings(backends, "papyri", "0.0.10", { visibility: "unlisted" })
    ).toBe(true);
    expect((await rawStore.getMeta("papyri", "0.0.10"))?.settings).toEqual({
      visibility: "unlisted",
    });
    expect(await listIngestedPackages(graphDb)).toEqual([]);
    expect(await listBundlesFromDb(graphDb)).toEqual([
      { pkg: "papyri", version: "0.0.10", unlisted: true },
    ]);
    expect(await getVersionStatus(graphDb, "papyri", "0.0.10")).toEqual({
      kind: "unlisted",
      latestVersion: null,
    });
  });

  it("stays unlisted across a re-upload and a reingest", async () => {
    await rawStore.put("papyri", "0.0.10", compressed);
    expect((await rawStore.getMeta("papyri", "0.0.10"))?.settings?.visibility).toBe("unlisted");
    await graphDb.clear();
    await ingest();
    expect((await listBundlesFromDb(graphDb))[0]?.unlisted).toBe(true);
  });

  it("lists it again, leaving no settings row", async () => {
    expect(await setVersionSettings(backends, "papyri", "0.0.10", { visibility: "listed" })).toBe(
      true
    );
    expect(db.prepare("SELECT COUNT(*) AS n FROM version_settings").get()).toEqual({ n: 0 });
    expect((await getVersionStatus(graphDb, "papyri", "0.0.10")).kind).toBe("latest");
  });
});
