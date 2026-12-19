/**
 * Request-scoped storage backend factory.
 *
 * Returns a `{ blobStore, graphDb, rawStore }` triple backed by the local
 * filesystem + SQLite under `~/.papyri/ingest/` (or the paths set by
 * `PAPYRI_INGEST_DIR` / `PAPYRI_INGEST_DB`).
 *
 * Node built-ins and the native `better-sqlite3` binding are loaded via dynamic
 * `import()` so Vite/Rollup can tree-shake them in future build targets.
 * `papyri-ingest` is imported statically: it is a workspace package whose
 * `import` condition points at TypeScript source, so it must be bundled rather
 * than left as a runtime external.
 */
import {
  applyMigrations,
  FsBlobStore,
  FsRawStore,
  SqliteGraphDb,
  type BlobStore,
  type GraphDb,
  type RawStore,
} from "papyri-ingest";
import { ingestDb, ingestDir } from "./paths.ts";
import { currentRole } from "./role.ts";
// Type-only import; erased at compile time.
import type BetterSqlite3 from "better-sqlite3";

export interface Backends {
  blobStore: BlobStore;
  graphDb: GraphDb;
  rawStore: RawStore;
}

async function nodeBackends(): Promise<Backends> {
  const fs = await import(/* @vite-ignore */ "node:fs");
  const path = await import(/* @vite-ignore */ "node:path");
  const url = await import(/* @vite-ignore */ "node:url");
  const sqliteMod = (await import(/* @vite-ignore */ "better-sqlite3")) as {
    default: typeof BetterSqlite3;
  };
  const Database = sqliteMod.default;

  // Both paths come from `shared/lib/paths.ts` so PAPYRI_INGEST_DIR and
  // PAPYRI_INGEST_DB are honoured here exactly as documented; the DB may
  // live outside the data root, so create its directory too.
  const dataDir = ingestDir();
  const dbPath = ingestDb();

  // Resolve the migrations directory via import.meta.resolve so this works
  // whether the ingest package is bundled inline by Vite or loaded as an
  // external. import.meta.url here may point to the bundle file rather than
  // ingest/src/ingest.ts, so we cannot use migrationsDir() from ingest.ts
  // directly — instead we let Node.js search node_modules upward at runtime.
  const sentinelUrl = import.meta.resolve("papyri-ingest/migrations/0001_init.sql");
  const migrationsPath = path.dirname(url.fileURLToPath(sentinelUrl));

  let db: BetterSqlite3.Database;
  if (currentRole() === "docs") {
    // The docs process only reads. The admin process owns the DB: it creates
    // it, sets WAL mode (persistent in the file), and applies migrations, so
    // two processes never race a schema change. SQLite in WAL mode lets this
    // read-only connection see each commit the admin process makes.
    db = new Database(dbPath, { readonly: true, fileMustExist: true }) as BetterSqlite3.Database;
    const current = (db.prepare("PRAGMA user_version").get() as { user_version: number })
      .user_version;
    const expected = latestMigration(fs.readdirSync(migrationsPath));
    if (current !== expected) {
      db.close();
      throw new Error(
        `graph DB ${dbPath} is at schema ${current}, this build expects ${expected}; ` +
          "the admin process applies migrations on start"
      );
    }
  } else {
    fs.mkdirSync(dataDir, { recursive: true });
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    db = new Database(dbPath) as BetterSqlite3.Database;
    for (const sql of ["PRAGMA journal_mode = WAL", "PRAGMA synchronous = NORMAL"]) {
      db.prepare(sql).run();
    }
    applyMigrations(db, migrationsPath);
  }

  return {
    blobStore: new FsBlobStore(dataDir),
    graphDb: new SqliteGraphDb(db),
    rawStore: new FsRawStore(dataDir),
  };
}

/** Highest `NNNN` among `NNNN_*.sql` migration file names. */
export function latestMigration(files: readonly string[]): number {
  return Math.max(
    0,
    ...files.filter((f) => f.endsWith(".sql")).map((f) => Number.parseInt(f.slice(0, 4), 10))
  );
}

let _cached: Promise<Backends> | null = null;

export async function getBackends(): Promise<Backends> {
  if (!_cached) {
    // Do not memoize a failure: a docs process that starts before the admin
    // process has created or migrated the DB must recover once it has.
    _cached = nodeBackends().catch((err: unknown) => {
      _cached = null;
      throw err;
    });
  }
  return _cached;
}

/**
 * Return the expected upload token, or `undefined` when auth is disabled
 * (local development without the env var set).
 */
export async function getUploadToken(): Promise<string | undefined> {
  return process.env.PAPYRI_UPLOAD_TOKEN || undefined;
}
