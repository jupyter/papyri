/**
 * Ingester — TypeScript ingest engine; IR source of truth: papyri/ingested_doc.py.
 *
 * Accepts a decoded `Bundle` Node from a `.papyri` artifact
 * (`ingestBundle(node)`) and writes its contents into the cross-link graph
 * store via the `BlobStore` + `GraphDb` abstractions. The packed `.papyri`
 * artifact is the only ingest input — there is no directory-based path.
 *
 * The default backend is Node fs + better-sqlite3, built from `ingestDir`.
 * Pre-built backends can be injected via the `backends` option.
 *
 * What this does vs the Python version
 * -------------------------------------
 * The Python Ingester runs an IngestVisitor pass that resolves unresolved
 * CrossRef nodes against the set of all already-ingested qualnames. This
 * TypeScript version skips that cross-ref resolution pass for now: nodes are
 * stored as-is and the viewer falls back to graph lookups for any ref that
 * isn't already fully resolved. Forward-ref links are still recorded in the
 * graph so back-references work.
 */

import { readdirSync, readFileSync, mkdirSync } from "node:fs";
import { join, extname, dirname, posix } from "node:path";
import { fileURLToPath } from "node:url";
import { encode as cborEncode } from "cbor-x";
import { blake2b } from "@noble/hashes/blake2b.js";
import Database from "better-sqlite3";
import { encode, generatedDocToIngested } from "./encoder.js";
import type { TypedNode } from "./encoder.js";
import { assertBundle, assertSafeUrls } from "./bundle.js";
import { parseKeyStr, type Key } from "./keys.js";
import { collectForwardRefs, collectForwardRefsFromSection } from "./visitor.js";
import { FsBlobStore, keyToPath, type BlobStore } from "./blob-store.js";
import { SqliteGraphDb, type GraphDb, type BatchStmt, type NodeIndexRow } from "./graph-db.js";
import {
  DEFAULT_VERSION_SETTINGS,
  versionSettingsStmt,
  type VersionSettings,
} from "./version-settings.js";

const DIGEST_SIZE = 16;

// Max concurrent blob puts during a bundle flush.
const BLOB_CONCURRENCY = 100;

// Fields that change across rebuilds without reflecting any user-visible
// content change. We strip them before computing the content digest so the
// version-diff "changed" bucket isn't dominated by churn from
// `inspect.getsourcelines()` shifting under unrelated edits or
// `inspect.getfile()` returning different absolute paths across environments.
const VOLATILE_FIELDS_BY_TYPE: Record<string, ReadonlySet<string>> = {
  IngestedDoc: new Set(["item_line", "item_file"]),
  // Figure.value is a RefInfo pointing into the bundle's `assets/`
  // directory. The underlying image bytes (matplotlib output, embedded
  // PNGs, etc.) are non-deterministic across rebuilds, so the asset
  // identity churns and would otherwise propagate into every containing
  // doc/section/example digest. Null the RefInfo for hashing — Figure
  // presence and ordering still count, only the asset identity is
  // volatile. Image.url is the same story for narrative `.. image::`.
  Figure: new Set(["value"]),
  Image: new Set(["url"]),
};

function stripVolatileFields<T>(node: T): T {
  if (!node || typeof node !== "object") return node;
  if (Array.isArray(node)) {
    return node.map((v) => stripVolatileFields(v)) as unknown as T;
  }
  const obj = node as Record<string, unknown>;
  const t = typeof obj.__type === "string" ? obj.__type : null;
  const drop = t ? VOLATILE_FIELDS_BY_TYPE[t] : undefined;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (drop?.has(k)) {
      out[k] = null;
      continue;
    }
    out[k] = stripVolatileFields(v);
  }
  return out as T;
}

// ---------------------------------------------------------------------------
// Schema bootstrap (Node-mode SQLite)
// ---------------------------------------------------------------------------

const PRAGMAS = [
  "PRAGMA foreign_keys = 1",
  "PRAGMA journal_mode = WAL",
  "PRAGMA synchronous = NORMAL",
  "PRAGMA cache_size = -65536",
  "PRAGMA mmap_size = 268435456",
];

/**
 * Configure a read-write connection to the graph DB. Every opener must call
 * this: `foreign_keys` is off by default in SQLite and is per connection, so
 * without it the schema's cascades silently do nothing.
 */
export function applyPragmas(db: Database.Database): void {
  for (const p of PRAGMAS) db.prepare(p).run();
}

function migrationsDir(): string {
  return join(dirname(fileURLToPath(import.meta.url)), "..", "migrations");
}

function splitStatements(sql: string): string[] {
  const stripped = sql
    .split("\n")
    .filter((line) => !line.trim().startsWith("--"))
    .join("\n");
  return stripped
    .split(";")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

/**
 * Apply pending SQL migrations from `ingest/migrations/` to `db`.
 *
 * Versioning uses SQLite's `PRAGMA user_version`: a migration file named
 * `NNNN_*.sql` carries version `NNNN`, and after it is applied the DB's
 * `user_version` is bumped to `NNNN`. On each call we run only the files
 * whose number is greater than the stored `user_version`, in ascending
 * order. This applies to both freshly created and pre-existing DBs — the
 * long-running viewer calls this on startup so a schema change reaches a
 * live DB without a wipe.
 *
 * Each file (its statements + the version bump) runs in a single
 * transaction so a crash mid-file cannot leave the version half-advanced.
 * Migration bodies use `IF NOT EXISTS` where possible, so a re-run is a
 * no-op; `ALTER TABLE ADD COLUMN` (which SQLite has no `IF NOT EXISTS`
 * for) is kept safe by the version gate running it exactly once.
 *
 * @param db - The database to migrate.
 * @param dir - Path to the migrations directory. When omitted, resolved
 *   relative to this source file — correct for the standalone CLI and
 *   tests, but callers in a bundled context (e.g. the viewer's
 *   `backends.ts`) must pass an explicit path via `import.meta.resolve`.
 */
export function applyMigrations(db: Database.Database, dir?: string): void {
  const resolvedDir = dir ?? migrationsDir();
  const current = (db.prepare("PRAGMA user_version").get() as { user_version: number })
    .user_version;
  const files = readdirSync(resolvedDir)
    .filter((f) => f.endsWith(".sql"))
    .map((f) => ({ file: f, num: Number.parseInt(f.slice(0, 4), 10) }))
    .filter((m) => m.num > current)
    .sort((a, b) => a.num - b.num);
  for (const { file, num } of files) {
    const stmts = splitStatements(readFileSync(join(resolvedDir, file), "utf8"));
    // user_version cannot be a bound `?` parameter; `num` is a parsed
    // integer from the filename, not user input, so interpolation is safe.
    db.transaction(() => {
      for (const stmt of stmts) db.prepare(stmt).run();
      db.prepare(`PRAGMA user_version = ${num}`).run();
    })();
    console.log(`  migration applied: ${file} (user_version=${num})`);
  }
}

/**
 * Build Node-mode backends (filesystem blob store + better-sqlite3 graph
 * db). Applies migrations on init. Used by `Ingester` when the caller
 * provides `ingestDir` instead of explicit backends.
 */
function openNodeBackends(ingestDir: string): { blobStore: BlobStore; graphDb: GraphDb } {
  mkdirSync(ingestDir, { recursive: true });
  const dbPath = join(ingestDir, "papyri.db");
  const db = new Database(dbPath);
  applyPragmas(db);
  applyMigrations(db);
  return {
    blobStore: new FsBlobStore(ingestDir),
    graphDb: new SqliteGraphDb(db),
  };
}

// ---------------------------------------------------------------------------
// Ingester
// ---------------------------------------------------------------------------

/**
 * Per-section progress callback. Invoked at most once per N writes
 * (currently per-chunk for `module`, per-item for the smaller sections).
 * `phase` is one of "examples" | "assets" | "docs" | "module". `done`
 * and `total` are item counts within the phase. The callback may be
 * async; ingest awaits it before continuing. Throwing is non-fatal —
 * ingest swallows errors and proceeds, so a closed stream writer
 * cannot abort an in-flight ingest.
 */
export type ProgressCallback = (phase: string, done: number, total: number) => void | Promise<void>;

export interface IngestOptions {
  /**
   * Custom Node ingest directory (defaults to ~/.papyri/ingest). Ignored
   * when `backends` is set.
   */
  ingestDir?: string;
  /**
   * Pre-built async backends. Overrides the default fs + SQLite pair.
   */
  backends?: { blobStore: BlobStore; graphDb: GraphDb };
}

function defaultIngestDir(): string {
  const override = process.env["PAPYRI_INGEST_DIR"];
  if (override) return override;
  return join(process.env["HOME"] ?? "/root", ".papyri", "ingest");
}

export class Ingester {
  private blobStore: BlobStore;
  private graphDb: GraphDb;

  constructor(opts: IngestOptions = {}) {
    if (opts.backends) {
      this.blobStore = opts.backends.blobStore;
      this.graphDb = opts.backends.graphDb;
    } else {
      const dir = opts.ingestDir ?? defaultIngestDir();
      const b = openNodeBackends(dir);
      this.blobStore = b.blobStore;
      this.graphDb = b.graphDb;
    }
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * Ingest a decoded `Bundle` Node — the sole ingest entry point. The Bundle
   * comes from a `.papyri` artifact (gunzip + cbor-decode); both the viewer's
   * PUT /api/bundle handler and the standalone CLI feed it here.
   *
   * The result replaces whatever the store held for this (module, version).
   * An ingest that fails or is killed at any point is repaired by running it
   * again. Blobs and graph rows live in two stores that cannot commit
   * together, so the order of writes is what guarantees that:
   *
   *   1. clear `bundles.content_hash`, which says "this exact artifact is
   *      fully ingested" and lets `papyri upload` skip an upload;
   *   2. write every blob (each one atomically);
   *   3. replace the bundle's graph rows, in one transaction;
   *   4. delete the blobs the new bundle no longer has;
   *   5. set `content_hash`.
   *
   * So a graph row with `has_blob = 1` always has its blob, and steps 3 and 4
   * work from what the store holds, never from what an earlier ingest is
   * assumed to have completed.
   *
   * Not safe to run concurrently with another write to the same
   * (module, version): callers serialise those.
   */
  async ingestBundle(
    node: unknown,
    bundleSizeBytes?: number,
    onProgress?: ProgressCallback,
    contentHash?: string,
    settings: VersionSettings = DEFAULT_VERSION_SETTINGS,
  ): Promise<{ pkg: string; version: string }> {
    assertBundle(node);
    assertSafeUrls(node);
    const bundle = node;
    const root = bundle.module;
    const version = bundle.version;
    const aliases = (bundle.aliases ?? {}) as Record<string, string>;

    // Per-phase wall-clock timings so we can tell where time goes.
    const t0 = Date.now();
    const elapsed = () => `${((Date.now() - t0) / 1000).toFixed(2)}s`;

    // Progress emit helper. Errors are swallowed so a broken stream writer
    // (e.g. client disconnect) never aborts an in-flight ingest.
    const emit = async (phase: string, done: number, total: number) => {
      if (!onProgress) return;
      try {
        await onProgress(phase, done, total);
      } catch {
        /* progress is best-effort */
      }
    };

    // --- Accumulate blobs and graph statements (pure CPU, no I/O) ---
    // Node and link inserts are collected separately so that every node a
    // link refers to is inserted before it.
    const blobPuts: { key: Key; bytes: Uint8Array }[] = [];
    const nodeStmts: BatchStmt[] = [];
    const linkStmts: BatchStmt[] = [];

    const stage = (key: Key, bytes: Uint8Array, refs: Key[], digestInput?: Uint8Array): void => {
      blobPuts.push({ key, bytes });
      const s = buildInsertStmts(key, bytes, refs, digestInput);
      nodeStmts.push(...s.nodeStmts);
      linkStmts.push(...s.linkStmts);
    };

    const exEntries = Object.entries(bundle.examples ?? {});
    for (const [name, section] of exEntries) {
      stage(
        { module: root, version, kind: "examples", path: name },
        encode(section),
        collectForwardRefsFromSection(section),
        encode(stripVolatileFields(section)),
      );
    }
    if (exEntries.length > 0) {
      console.log(`  [${elapsed()}] examples: ${exEntries.length} staged`);
      await emit("examples", exEntries.length, exEntries.length);
    }

    const asEntries = Object.entries(bundle.assets ?? {});
    for (const [name, raw] of asEntries) {
      stage({ module: root, version, kind: "assets", path: name }, toUint8(raw), []);
    }
    if (asEntries.length > 0) {
      console.log(`  [${elapsed()}] assets: ${asEntries.length} staged`);
      await emit("assets", asEntries.length, asEntries.length);
    }

    stage(
      { module: root, version, kind: "meta", path: "aliases.cbor" },
      cborEncode(aliases) as Uint8Array,
      [],
    );

    let storedLogoName: string | null = null;
    if (bundle.logo) {
      const assets = (bundle.assets ?? {}) as Record<string, unknown>;
      const logoBytes = assets[bundle.logo];
      if (logoBytes !== undefined) {
        const ext = extname(bundle.logo);
        const destName = ext ? `logo${ext}` : "logo";
        stage({ module: root, version, kind: "meta", path: destName }, toUint8(logoBytes), []);
        storedLogoName = destName;
      }
    }

    const narrativeEntries = Object.entries(bundle.narrative ?? {});
    let docCount = 0;
    for (const [name, genDoc] of narrativeEntries) {
      const g = genDoc as TypedNode;
      if (g.__type !== "GeneratedDoc") {
        console.warn(`  docs: skipping ${name} (unexpected type ${g.__type})`);
        continue;
      }
      const ingestedDoc = generatedDocToIngested(g, name);
      stage(
        { module: root, version, kind: "docs", path: name },
        encode(ingestedDoc),
        collectForwardRefs(ingestedDoc),
        encode(stripVolatileFields(ingestedDoc)),
      );
      docCount++;
    }
    if (docCount > 0) {
      console.log(`  [${elapsed()}] docs: ${docCount} staged`);
      await emit("docs", docCount, narrativeEntries.length);
    }

    if (Array.isArray(bundle.toc) && bundle.toc.length > 0) {
      stage({ module: root, version, kind: "meta", path: "toc.cbor" }, encode(bundle.toc), []);
    }

    const apiEntries = Object.entries(bundle.api ?? {});
    const apiTotal = apiEntries.length;
    if (apiTotal > 0) console.log(`  [${elapsed()}] module: staging ${apiTotal} pages`);
    let apiCount = 0;
    for (const [qa, genDoc] of apiEntries) {
      const g = genDoc as TypedNode;
      if (g.__type !== "GeneratedDoc") {
        console.warn(`  module: skipping ${qa} (unexpected type ${g.__type})`);
        continue;
      }
      const modRoot = qa.split(/[.:]/, 1)[0];
      if (modRoot !== root) {
        console.warn(`  module: skipping ${qa} (root ${modRoot} != bundle root ${root})`);
        continue;
      }
      const ingestedDoc = generatedDocToIngested(g, qa);
      const keyQa = qa.includes(":") ? qa.split(":")[0]! : qa;
      const keyMod = keyQa.split(".")[0] ?? root;
      const encoded = encode(ingestedDoc);
      stage(
        { module: keyMod, version, kind: "module", path: qa },
        encoded,
        collectForwardRefs(ingestedDoc),
        encode(stripVolatileFields(ingestedDoc)),
      );
      apiCount++;
    }
    if (apiCount > 0) {
      console.log(`  [${elapsed()}] module: ${apiCount} staged`);
      await emit("module", apiCount, apiTotal);
    }

    const nodeIndexRows = this._collectNodeIndexRows(root, version, bundle);

    const metaForStore: Record<string, unknown> = { module: root, version };
    if (bundle.summary) metaForStore["summary"] = bundle.summary;
    if (bundle.github_slug) metaForStore["github_slug"] = bundle.github_slug;
    if (bundle.tag) metaForStore["tag"] = bundle.tag;
    if (storedLogoName !== null) metaForStore["logo"] = storedLogoName;
    else if (bundle.logo) metaForStore["logo"] = bundle.logo;
    for (const [k, v] of Object.entries((bundle.extra ?? {}) as Record<string, unknown>)) {
      if (!(k in metaForStore)) metaForStore[k] = v;
    }
    const metaBytes = cborEncode(metaForStore) as Uint8Array;

    const graphStmts: BatchStmt[] = [
      ...clearBundleStmts(root, version),
      ...nodeStmts,
      ...linkStmts,
      // A node without a blob only exists to be the target of a link. This
      // drops the pages the new bundle no longer has, and the link targets
      // only they (or an interrupted earlier ingest) referred to.
      {
        sql:
          "DELETE FROM nodes WHERE has_blob = 0" +
          " AND NOT EXISTS (SELECT 1 FROM links WHERE links.dest = nodes.id)",
      },
      ...nodeIndexRows.map(insertNodeIndexStmt),
      versionSettingsStmt(root, version, settings),
    ];
    if (bundleSizeBytes !== undefined) {
      graphStmts.push({
        sql:
          "INSERT INTO bundles(module, version, bundle_size_bytes, ingested_at, content_hash)" +
          " VALUES (?, ?, ?, ?, NULL)" +
          " ON CONFLICT(module, version) DO UPDATE SET" +
          " bundle_size_bytes=excluded.bundle_size_bytes, ingested_at=excluded.ingested_at," +
          " content_hash=NULL",
        params: [root, version, bundleSizeBytes, Math.floor(Date.now() / 1000)],
      });
    }

    // --- Write; see the doc comment for why in this order ---
    const setContentHash = (hash: string | null) =>
      this.graphDb.run("UPDATE bundles SET content_hash = ? WHERE module = ? AND version = ?", [
        hash,
        root,
        version,
      ]);
    await setContentHash(null);

    const tBlobs = Date.now();
    await this._putBlobsConcurrent(blobPuts, (msg) => console.log(`  [${elapsed()}] ${msg}`));
    await this.blobStore.putMeta(root, version, metaBytes);
    console.log(`  [${elapsed()}] ${blobPuts.length} blobs written in ${Date.now() - tBlobs}ms`);

    const tGraph = Date.now();
    await this.graphDb.batch(graphStmts);
    console.log(
      `  [${elapsed()}] ${graphStmts.length} graph stmts committed in ${Date.now() - tGraph}ms`,
    );

    const stale = await this._deleteStaleBlobs(
      root,
      version,
      blobPuts.map((b) => b.key),
    );
    if (stale > 0) console.log(`  [${elapsed()}] ${stale} stale blobs deleted`);

    if (contentHash !== undefined) await setContentHash(contentHash);

    console.log(`  [${elapsed()}] ingestBundle: done`);
    return { pkg: root, version };
  }

  async close(): Promise<void> {
    await this.graphDb.close();
  }

  // -------------------------------------------------------------------------
  // Ingest helpers (used by ingestBundle)
  // -------------------------------------------------------------------------

  /**
   * Delete the bundle's blobs that are not in `current`. Lists the store
   * rather than the graph, so it also finds blobs that an interrupted ingest
   * wrote without ever recording them. Returns the number deleted.
   */
  private async _deleteStaleBlobs(root: string, version: string, current: Key[]): Promise<number> {
    // list() returns normalised paths; key paths come from the bundle.
    const keep = new Set(current.map((k) => posix.normalize(keyToPath(k))));
    keep.add(`${root}/${version}/meta.cbor`);
    const stale = (await this.blobStore.list(`${root}/${version}/`)).filter((p) => !keep.has(p));
    for (const p of stale) await this.blobStore.delete(parseKeyStr(p));
    return stale.length;
  }

  /**
   * Put blobs concurrently up to BLOB_CONCURRENCY in-flight at a time. On
   * failure, no write is still running once this rejects.
   */
  private async _putBlobsConcurrent(
    blobs: { key: Key; bytes: Uint8Array }[],
    log?: (msg: string) => void,
  ): Promise<void> {
    if (blobs.length === 0) return;
    const store = this.blobStore;
    const total = blobs.length;
    let index = 0;
    let done = 0;
    const LOG_EVERY = 100;
    const worker = async (): Promise<void> => {
      while (true) {
        const i = index++;
        if (i >= total) break;
        try {
          await store.put(blobs[i]!.key, blobs[i]!.bytes);
        } catch (err) {
          index = total; // stop the other workers from starting more
          throw err;
        }
        const d = ++done;
        if (d % LOG_EVERY === 0 || d === total) log?.(`blobs: ${d}/${total}`);
      }
    };
    const results = await Promise.allSettled(
      Array.from({ length: Math.min(BLOB_CONCURRENCY, total) }, worker),
    );
    for (const r of results) if (r.status === "rejected") throw r.reason;
  }

  /** The node_index rows of every indexed IR node in the bundle. */
  private _collectNodeIndexRows(
    pkg: string,
    version: string,
    bundle: Record<string, unknown>,
  ): NodeIndexRow[] {
    // Node types to index: the ones the viewer's image-index and node browser care about.
    const indexedNodeTypes = new Set(["Image", "Math", "Code", "Figure", "Equation"]);

    const rows: NodeIndexRow[] = [];

    // Helper to collect nodes of indexed types from an IR tree.
    const collectNodes = (node: unknown, types: Set<string>): TypedNode[] => {
      const out: TypedNode[] = [];
      if (!node || typeof node !== "object") return out;
      if (Array.isArray(node)) {
        for (const item of node) out.push(...collectNodes(item, types));
        return out;
      }
      const n = node as Record<string, unknown>;
      if (typeof n.__type === "string" && types.has(n.__type)) {
        out.push(n as TypedNode);
      }
      for (const val of Object.values(n)) {
        if (val && typeof val === "object") {
          out.push(...collectNodes(val, types));
        }
      }
      return out;
    };

    // Helper to construct page href for a given key.
    const pageHrefForKey = (key: Key): string => {
      if (key.kind === "module") {
        // API page: /project/<pkg>/<version>/<qualname>/
        return `/project/${pkg}/${version}/${key.path.replace(/:/g, "$")}/`;
      } else if (key.kind === "docs") {
        // Narrative doc: /project/<pkg>/<version>/docs/<path-segments>/
        const segments = key.path.split(":").map(encodeURIComponent).join("/");
        return `/project/${pkg}/${version}/docs/${segments}/`;
      } else if (key.kind === "examples") {
        // Example: /project/<pkg>/<version>/examples/<path-segments>/
        const segments = key.path.split("/").map(encodeURIComponent).join("/");
        return `/project/${pkg}/${version}/examples/${segments}/`;
      }
      return "";
    };

    // Scan API pages (modules).
    const apiEntries = Object.entries(bundle.api ?? {}) as [string, unknown][];
    for (const [qa, doc] of apiEntries) {
      const d = doc as TypedNode | undefined;
      if (!d || d.__type !== "GeneratedDoc") continue;

      // Get the ingest-ready form so we have all the fields.
      const ingestedDoc = generatedDocToIngested(d, qa);
      const collectedNodes = collectNodes(ingestedDoc, indexedNodeTypes);

      const key: Key = {
        module: pkg.split(".")[0] ?? pkg,
        version,
        kind: "module",
        path: qa,
      };

      for (const n of collectedNodes) {
        rows.push({
          pkg,
          ver: version,
          node_type: n.__type,
          content: JSON.stringify(n),
          page_href: pageHrefForKey(key),
          page_kind: "api",
          page_qa: qa,
        });
      }
    }

    // Scan narrative docs.
    const docEntries = Object.entries(bundle.narrative ?? {}) as [string, unknown][];
    for (const [docKey, doc] of docEntries) {
      const d = doc as TypedNode | undefined;
      if (!d || d.__type !== "GeneratedDoc") continue;

      const ingestedDoc = generatedDocToIngested(d, docKey);
      const collectedNodes = collectNodes(ingestedDoc, indexedNodeTypes);

      const key: Key = {
        module: pkg.split(".")[0] ?? pkg,
        version,
        kind: "docs",
        path: docKey,
      };

      for (const n of collectedNodes) {
        rows.push({
          pkg,
          ver: version,
          node_type: n.__type,
          content: JSON.stringify(n),
          page_href: pageHrefForKey(key),
          page_kind: "docs",
          page_qa: docKey,
        });
      }
    }

    // Scan examples.
    const exEntries = Object.entries(bundle.examples ?? {}) as [string, unknown][];
    for (const [exPath, section] of exEntries) {
      const s = section as TypedNode | undefined;
      if (!s) continue;

      const collectedNodes = collectNodes(s, indexedNodeTypes);

      const key: Key = {
        module: pkg.split(".")[0] ?? pkg,
        version,
        kind: "examples",
        path: exPath,
      };

      for (const n of collectedNodes) {
        rows.push({
          pkg,
          ver: version,
          node_type: n.__type,
          content: JSON.stringify(n),
          page_href: pageHrefForKey(key),
          page_kind: "example",
          page_qa: exPath,
        });
      }
    }

    return rows;
  }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/**
 * Empty a bundle's part of the graph ahead of re-inserting it. Its nodes stay,
 * as targets of the links other bundles have into it.
 */
function clearBundleStmts(pkg: string, version: string): BatchStmt[] {
  return [
    {
      sql: "DELETE FROM links WHERE source IN (SELECT id FROM nodes WHERE package=? AND version=?)",
      params: [pkg, version],
    },
    {
      sql: "UPDATE nodes SET has_blob=0, digest=NULL WHERE package=? AND version=?",
      params: [pkg, version],
    },
    { sql: "DELETE FROM node_index WHERE pkg=? AND ver=?", params: [pkg, version] },
  ];
}

/** Graph statements that record one blob and its outgoing links. */
function buildInsertStmts(
  key: Key,
  bytes: Uint8Array,
  refs: Key[],
  digestInput?: Uint8Array,
): { nodeStmts: BatchStmt[]; linkStmts: BatchStmt[] } {
  const digest = blake2b(digestInput ?? bytes, { dkLen: DIGEST_SIZE });
  const insNode =
    "INSERT OR IGNORE INTO nodes(package, version, category, identifier) VALUES (?, ?, ?, ?)";
  const updBlob =
    "UPDATE nodes SET has_blob=1, digest=? WHERE package=? AND version=? AND category=? AND identifier=?";
  const insLink =
    "INSERT OR IGNORE INTO links(source, dest) VALUES (" +
    "(SELECT id FROM nodes WHERE package=? AND version=? AND category=? AND identifier=?), " +
    "(SELECT id FROM nodes WHERE package=? AND version=? AND category=? AND identifier=?)" +
    ")";
  return {
    nodeStmts: [
      { sql: insNode, params: [key.module, key.version, key.kind, key.path] },
      { sql: updBlob, params: [digest, key.module, key.version, key.kind, key.path] },
      ...refs.map((r) => ({ sql: insNode, params: [r.module, r.version, r.kind, r.path] })),
    ],
    linkStmts: refs.map((r) => ({
      sql: insLink,
      params: [key.module, key.version, key.kind, key.path, r.module, r.version, r.kind, r.path],
    })),
  };
}

function insertNodeIndexStmt(row: NodeIndexRow): BatchStmt {
  return {
    sql:
      "INSERT INTO node_index(pkg, ver, node_type, content, page_href, page_kind, page_qa)" +
      " VALUES (?, ?, ?, ?, ?, ?, ?)",
    params: [
      row.pkg,
      row.ver,
      row.node_type,
      row.content,
      row.page_href,
      row.page_kind,
      row.page_qa,
    ],
  };
}

function toUint8(v: unknown): Uint8Array {
  if (v instanceof Uint8Array) return v;
  if (v && typeof v === "object" && "byteLength" in (v as object)) {
    const b = v as ArrayBufferView;
    return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  }
  throw new Error(`expected bytes, got ${typeof v}`);
}
