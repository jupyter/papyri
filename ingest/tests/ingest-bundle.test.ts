/**
 * End-to-end tests for Ingester.ingestBundle on the real filesystem + SQLite
 * backends: what a bundle turns into, that a re-upload replaces it, and that
 * an ingest interrupted at any write is repaired by running it again.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import Database from "better-sqlite3";
import {
  applyMigrations,
  applyPragmas,
  decode,
  deleteBundle,
  FsBlobStore,
  FsRawStore,
  Ingester,
  SqliteGraphDb,
  type BlobStore,
  type GraphDb,
  type TypedNode,
} from "../src/index.ts";

// Real `papyri pack` output; see viewer/tests/e2e-pipeline.test.ts.
const FIXTURE = join(import.meta.dirname, "../../viewer/tests/fixtures/papyri-0.0.10.papyri");
const fixture = decode<TypedNode>(gunzipSync(readFileSync(FIXTURE))) as TypedNode & {
  api: Record<string, TypedNode>;
};
const EXAMPLE = "papyri.examples:example1"; // links to builtins:int
const OTHER = Object.keys(fixture.api).find((qa) => qa !== EXAMPLE)!;

function crossRef(module: string, version: string, path: string): TypedNode {
  const reference = {
    __type: "RefInfo",
    __tag: 4000,
    module,
    version,
    kind: "module",
    path,
  };
  return { __type: "CrossRef", __tag: 4002, value: path, reference, kind: "exists" };
}

/** A page of the fixture whose only outgoing links are `refs`. */
function page(...refs: TypedNode[]): TypedNode {
  return {
    ...fixture.api[EXAMPLE]!,
    _content: {
      Summary: {
        __type: "Section",
        __tag: 4015,
        children: [{ __type: "Paragraph", __tag: 4045, children: refs }],
        title: null,
        level: 0,
        target: null,
      },
    },
  };
}

function bundle(fields: Record<string, unknown>, module = "papyri"): TypedNode {
  return {
    ...fixture,
    module,
    version: "1.0",
    aliases: {},
    api: {},
    narrative: {},
    examples: {},
    assets: {},
    toc: [],
    logo: "",
    ...fields,
  } as TypedNode;
}

const V1 = bundle({
  api: { [EXAMPLE]: fixture.api[EXAMPLE], [OTHER]: page(crossRef("gone", "1", "gone.only_v1")) },
  narrative: { intro: page(crossRef("papyri", "1.0", OTHER)) },
  assets: { "a.png": new Uint8Array([1, 2, 3]) },
});
// Drops OTHER, intro and a.png; keeps EXAMPLE with other links; adds guide and b.png.
const V2 = bundle({
  api: { [EXAMPLE]: page(crossRef("kept", "1", "kept.by_v2")) },
  narrative: { guide: page() },
  assets: { "b.png": new Uint8Array([4, 5]) },
});

interface Store {
  dir: string;
  db: Database.Database;
  blobStore: BlobStore;
  graphDb: GraphDb;
}

const stores: Store[] = [];

function openStore(): Store {
  const dir = mkdtempSync(join(tmpdir(), "papyri-ingest-"));
  const db = new Database(join(dir, "papyri.db"));
  applyPragmas(db);
  applyMigrations(db);
  const store = { dir, db, blobStore: new FsBlobStore(dir), graphDb: new SqliteGraphDb(db) };
  stores.push(store);
  return store;
}

async function ingest(store: Store, node: TypedNode, hash: string): Promise<void> {
  const { blobStore, graphDb } = store;
  await new Ingester({ backends: { blobStore, graphDb } }).ingestBundle(node, 10, undefined, hash);
}

/** Everything readers can see, free of row ids and timestamps. */
async function snapshot(store: Store) {
  const all = (sql: string) => store.db.prepare(sql).all();
  const name = (t: string) =>
    `${t}.package || '/' || ${t}.version || '/' || ${t}.category || '/' || ${t}.identifier`;
  const blobs: Record<string, string> = {};
  for (const p of await store.blobStore.list("papyri/")) {
    blobs[p] = readFileSync(join(store.dir, p)).toString("hex");
  }
  return {
    blobs,
    nodes: all(
      `SELECT ${name("n")} AS node, has_blob, hex(digest) AS digest FROM nodes n ORDER BY 1`,
    ),
    links: all(
      `SELECT ${name("s")} AS source, ${name("d")} AS dest FROM links l` +
        " JOIN nodes s ON s.id = l.source JOIN nodes d ON d.id = l.dest ORDER BY 1, 2",
    ),
    bundles: all("SELECT module, version, content_hash FROM bundles ORDER BY 1, 2"),
    nodeIndex: all(
      "SELECT pkg, ver, node_type, content, page_qa FROM node_index ORDER BY 1, 2, 5, 4",
    ),
  };
}

/** Every has_blob=1 row must have its blob: readers follow one to the other. */
async function missingBlobs(store: Store): Promise<unknown[]> {
  const rows = store.db.prepare("SELECT * FROM nodes WHERE has_blob = 1").all() as {
    package: string;
    version: string;
    category: string;
    identifier: string;
  }[];
  const missing = [];
  for (const r of rows) {
    const key = { module: r.package, version: r.version, kind: r.category, path: r.identifier };
    if (!(await store.blobStore.has(key))) missing.push(key);
  }
  return missing;
}

/**
 * The same store, dying at write number `n` (from 0): that write and all later
 * ones fail, as if the process had been killed there.
 */
function dyingAt(store: Store, n: number): Store & { died: () => boolean } {
  let writes = 0;
  const guard = <T extends object>(target: T, methods: string[]): T =>
    new Proxy(target, {
      get(t, prop) {
        const value = Reflect.get(t, prop) as unknown;
        if (typeof value !== "function") return value;
        return (...args: unknown[]) => {
          if (methods.includes(String(prop)) && writes++ >= n) {
            return Promise.reject(new Error("killed"));
          }
          return (value as (...a: unknown[]) => unknown).apply(t, args);
        };
      },
    });
  return {
    ...store,
    blobStore: guard(store.blobStore, ["put", "putMeta", "delete"]),
    graphDb: guard(store.graphDb, ["run", "batch"]),
    died: () => writes > n,
  };
}

beforeEach(() => {
  vi.spyOn(console, "log").mockImplementation(() => {});
});

afterEach(() => {
  vi.restoreAllMocks();
  for (const s of stores.splice(0)) {
    s.db.close();
    rmSync(s.dir, { recursive: true, force: true });
  }
});

describe("ingestBundle", () => {
  it("stores blobs, nodes, links and the bundles row", async () => {
    const store = openStore();
    await ingest(store, V1, "h1");
    const s = await snapshot(store);
    expect(Object.keys(s.blobs)).toEqual(
      [
        "papyri/1.0/assets/a.png",
        "papyri/1.0/docs/intro",
        "papyri/1.0/meta.cbor",
        "papyri/1.0/meta/aliases.cbor",
        `papyri/1.0/module/${EXAMPLE}`,
        `papyri/1.0/module/${OTHER}`,
      ].sort(),
    );
    expect(s.links).toContainEqual({
      source: "papyri/1.0/docs/intro",
      dest: `papyri/1.0/module/${OTHER}`,
    });
    expect(s.links).toContainEqual({
      source: `papyri/1.0/module/${OTHER}`,
      dest: "gone/1/module/gone.only_v1",
    });
    expect(s.bundles).toEqual([{ module: "papyri", version: "1.0", content_hash: "h1" }]);
    expect(await missingBlobs(store)).toEqual([]);
  });

  it("replaces the previous upload of the same version", async () => {
    const store = openStore();
    await ingest(store, V1, "h1");
    await ingest(store, V2, "h2");
    const clean = openStore();
    await ingest(clean, V2, "h2");
    expect(await snapshot(store)).toEqual(await snapshot(clean));
  });

  it("keeps other bundles' links to a page the new upload dropped", async () => {
    const store = openStore();
    await ingest(store, V1, "h1");
    const other = bundle({ narrative: { uses: page(crossRef("papyri", "1.0", OTHER)) } }, "zother");
    await ingest(store, other, "o");
    await ingest(store, V2, "h2");
    const s = await snapshot(store);
    expect(s.links).toContainEqual({
      source: "zother/1.0/docs/uses",
      dest: `papyri/1.0/module/${OTHER}`,
    });
    expect(s.nodes).toContainEqual({
      node: `papyri/1.0/module/${OTHER}`,
      has_blob: 0,
      digest: "",
    });
  });

  it("deletes a bundle completely", async () => {
    const store = openStore();
    const rawStore = new FsRawStore(store.dir);
    await ingest(store, V1, "h1");
    await deleteBundle({ ...store, rawStore }, "papyri", "1.0");
    const s = await snapshot(store);
    expect(s.blobs).toEqual({});
    expect(s.links).toEqual([]);
    expect(s.bundles).toEqual([]);
  });
});

describe("an ingest killed at any write", () => {
  for (const [label, before] of [
    ["first upload", null],
    ["re-upload", V1],
  ] as const) {
    it(`is repaired by the next one (${label})`, async () => {
      const clean = openStore();
      await ingest(clean, V2, "h2");
      const expected = await snapshot(clean);

      let n = 0;
      for (; ; n++) {
        const store = openStore();
        if (before) await ingest(store, before, "h1");
        const dying = dyingAt(store, n);
        const outcome = await ingest(dying, V2, "h2").then(
          () => "done",
          (err: Error) => err.message,
        );
        if (!dying.died()) break;
        expect(outcome).toBe("killed");

        expect(await missingBlobs(store), `write ${n}`).toEqual([]);
        // A set content_hash makes `papyri upload` skip that artifact, so it
        // must not survive a partial write. Dying at write 0 changed nothing.
        const { bundles } = await snapshot(store);
        const hash = (bundles as { content_hash: string | null }[])[0]?.content_hash ?? null;
        expect(hash, `write ${n}`).toBe(before && n === 0 ? "h1" : null);

        // V1 went in before, but its leftovers must not outlive the retry, nor
        // may those of an interrupted upload with different contents.
        await ingest(store, V2, "h2");
        expect(await snapshot(store), `write ${n}`).toEqual(expected);
      }
      expect(n).toBeGreaterThan(5);
    });
  }

  it("leaves nothing behind when the next upload has other contents", async () => {
    const clean = openStore();
    await ingest(clean, V2, "h2");
    const expected = await snapshot(clean);
    for (let n = 0; ; n++) {
      const store = openStore();
      const dying = dyingAt(store, n);
      await ingest(dying, V1, "h1").catch(() => {});
      await ingest(store, V2, "h2");
      expect(await snapshot(store), `write ${n}`).toEqual(expected);
      if (!dying.died()) break;
    }
  });
});
