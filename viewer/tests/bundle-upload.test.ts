// PUT /api/bundle end to end (handler + real fs/SQLite backends): what the
// store and the raw archive hold after a good, a refused and a failed upload.
import { describe, it, expect, beforeAll, afterAll, vi } from "vitest";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { gunzipSync, gzipSync } from "node:zlib";
import { decode, encode, FsRawStore, type TypedNode } from "papyri-ingest";
import { withBundleLock } from "../src/console/lib/bundle-lock.ts";

const good = readFileSync(
  path.resolve(import.meta.dirname, "fixtures", "papyri-0.0.10.papyri")
);
const dir = mkdtempSync(path.join(tmpdir(), "papyri-upload-"));
const rawStore = new FsRawStore(dir);

let route: typeof import("../src/console/public/routes/api/bundle.ts");

beforeAll(async () => {
  vi.stubEnv("PAPYRI_INGEST_DIR", dir);
  vi.stubEnv("PAPYRI_INGEST_DB", path.join(dir, "papyri.db"));
  vi.stubEnv("PAPYRI_AUTH_DB", path.join(dir, "auth.db"));
  vi.stubEnv("PAPYRI_DEV_SEED", "0");
  vi.stubEnv("PAPYRI_UPLOAD_TOKEN", "tok");
  vi.spyOn(console, "log").mockImplementation(() => {});
  route = await import("../src/console/public/routes/api/bundle.ts");
});

afterAll(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  rmSync(dir, { recursive: true, force: true });
});

const headers = { Authorization: "Bearer tok" };

/** Upload `artifact`; returns the last event of the response stream. */
async function upload(artifact: Uint8Array): Promise<Record<string, unknown>> {
  const request = new Request("http://localhost/api/bundle", {
    method: "PUT",
    headers,
    body: new Uint8Array(artifact),
  });
  const res = await route.PUT({ request } as never);
  expect(res.status).toBe(200);
  const lines = (await res.text()).trim().split("\n");
  return JSON.parse(lines.at(-1)!);
}

async function storedHash(): Promise<string | null> {
  const url = new URL("http://localhost/api/bundle?module=papyri&version=0.0.10");
  const res = await route.GET({ request: new Request(url, { headers }), url } as never);
  return ((await res.json()) as { stored_hash: string | null }).stored_hash;
}

describe("PUT /api/bundle", () => {
  it("archives and ingests a bundle", async () => {
    expect(await upload(good)).toMatchObject({ event: "done", pkg: "papyri", version: "0.0.10" });
    expect(Buffer.from((await rawStore.get("papyri", "0.0.10"))!).equals(good)).toBe(true);
    expect(await storedHash()).toMatch(/^[0-9a-f]{64}$/);
  });

  it("does not let a bundle that ingest refuses replace the archived one", async () => {
    const before = await storedHash();
    const bundle = decode<TypedNode>(gunzipSync(good)) as TypedNode & {
      api: Record<string, TypedNode>;
    };
    const doc = Object.values(bundle.api)[0]!;
    doc.arbitrary = [
      {
        __type: "Section",
        __tag: 4015,
        children: [
          { __type: "Link", __tag: 4049, children: [], url: "javascript:alert(1)", title: "" },
        ],
        title: null,
        level: 0,
        target: null,
      },
    ];
    const event = await upload(gzipSync(encode(bundle)));
    expect(event.event).toBe("error");
    expect(String(event.error)).toContain("disallowed scheme");
    expect(Buffer.from((await rawStore.get("papyri", "0.0.10"))!).equals(good)).toBe(true);
    expect(await storedHash()).toBe(before);
  });

  it("fails, changing nothing, when the bundle cannot be archived", async () => {
    const before = await storedHash();
    // A file where the store wants its temp directory makes every write fail.
    rmSync(path.join(dir, "_tmp"), { recursive: true });
    writeFileSync(path.join(dir, "_tmp"), "");
    expect((await upload(good)).event).toBe("error");
    rmSync(path.join(dir, "_tmp"));
    expect(Buffer.from((await rawStore.get("papyri", "0.0.10"))!).equals(good)).toBe(true);
    expect(await storedHash()).toBe(before);
  });
});

describe("withBundleLock", () => {
  it("runs holders of one version in turn, also after a failure", async () => {
    const log: string[] = [];
    const slow = (name: string, fail = false) => async () => {
      log.push(`${name} start`);
      await new Promise((r) => setTimeout(r, 5));
      log.push(`${name} end`);
      if (fail) throw new Error(name);
    };
    const a = withBundleLock("p", "1", slow("a", true));
    const b = withBundleLock("p", "1", slow("b"));
    await expect(a).rejects.toThrow("a");
    await b;
    expect(log).toEqual(["a start", "a end", "b start", "b end"]);
  });

  it("does not block another version", async () => {
    let release!: () => void;
    const held = withBundleLock("p", "1", () => new Promise<void>((r) => (release = r)));
    expect(await withBundleLock("p", "2", async () => "ran")).toBe("ran");
    release();
    await held;
  });
});
