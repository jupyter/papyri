import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { FsBlobStore, type GraphDb } from "papyri-ingest";
import { isTutorial, listDocs, listExamples, loadBundleNav } from "../src/docs/lib/nav.ts";

/** Backends whose graph DB reports `gen.value` as every bundle's ingest generation. */
function backendsAt(dir: string, gen: { value: number | null }) {
  const graphDb = {
    get: async () =>
      gen.value === null ? undefined : { ingested_at: gen.value, content_hash: "h" },
  } as unknown as GraphDb;
  return { blobStore: new FsBlobStore(dir), graphDb };
}

describe("nav.ts", () => {
  let dir: string;
  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), "papyri-viewer-nav-"));
  });
  afterEach(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  describe("isTutorial", () => {
    it("flags tutorial_ prefixed basenames", () => {
      expect(isTutorial("tutorial_intro")).toBe(true);
      expect(isTutorial("subdir/tutorial_nested")).toBe(true);
    });
    it("flags anything under tutorials/", () => {
      expect(isTutorial("tutorials/intro")).toBe(true);
      expect(isTutorial("tutorials/nested/deep")).toBe(true);
    });
    it("rejects regular doc paths", () => {
      expect(isTutorial("index")).toBe(false);
      expect(isTutorial("crossrefs")).toBe(false);
      expect(isTutorial("guide/usage")).toBe(false);
    });
    it("does not confuse mid-word matches", () => {
      // "contains tutorial_" but basename isn't prefixed
      expect(isTutorial("pretutorial_not_really")).toBe(false);
    });
  });

  describe("listDocs / listExamples", () => {
    const pkg = "pkg",
      ver = "1.0";

    it("read from the bundle's docs/ and examples/ dirs", async () => {
      await mkdir(join(dir, pkg, ver, "docs", "tutorials"), { recursive: true });
      await writeFile(join(dir, pkg, ver, "docs", "index"), "x");
      await writeFile(join(dir, pkg, ver, "docs", "crossrefs"), "x");
      await writeFile(join(dir, pkg, ver, "docs", "tutorials", "intro"), "x");

      await mkdir(join(dir, pkg, ver, "examples"), { recursive: true });
      await writeFile(join(dir, pkg, ver, "examples", "simple_plot.py"), "x");

      const store = new FsBlobStore(dir);
      expect(await listDocs(store, pkg, ver)).toEqual(["crossrefs", "index", "tutorials/intro"]);
      expect(await listExamples(store, pkg, ver)).toEqual(["simple_plot.py"]);
    });

    it("returns [] when the dir is absent", async () => {
      const store = new FsBlobStore(dir);
      expect(await listDocs(store, pkg, ver)).toEqual([]);
      expect(await listExamples(store, pkg, ver)).toEqual([]);
    });
  });

  describe("loadBundleNav", () => {

    it("splits tutorials off from docs by filename convention", async () => {
      const pkg = "pkg-split",
        ver = "1.0";
      await mkdir(join(dir, pkg, ver, "docs", "tutorials"), { recursive: true });
      await writeFile(join(dir, pkg, ver, "docs", "index"), "x");
      await writeFile(join(dir, pkg, ver, "docs", "tutorial_intro"), "x");
      await writeFile(join(dir, pkg, ver, "docs", "tutorials", "basics"), "x");
      await mkdir(join(dir, pkg, ver, "module"), { recursive: true });

      const nav = await loadBundleNav(backendsAt(dir, { value: null }), pkg, ver);
      expect(nav.docs.map((e) => e.name)).toEqual(["index"]);
      expect(nav.tutorials.map((e) => e.name).sort()).toEqual([
        "tutorial_intro",
        "tutorials/basics",
      ]);
    });

    it("produces URL hrefs that encode path segments", async () => {
      const pkg = "pkg-hrefs",
        ver = "1.0";
      await mkdir(join(dir, pkg, ver, "docs"), { recursive: true });
      await writeFile(join(dir, pkg, ver, "docs", "a b"), "x");
      const nav = await loadBundleNav(backendsAt(dir, { value: null }), pkg, ver);
      const entry = nav.docs.find((e) => e.name === "a b");
      expect(entry?.href).toBe(`/project/${pkg}/${ver}/docs/a%20b/`);
    });

    it("returns an empty view-model for a bare bundle dir", async () => {
      const pkg = "pkg-empty",
        ver = "1.0";
      const nav = await loadBundleNav(backendsAt(dir, { value: null }), pkg, ver);
      expect(nav.docs).toEqual([]);
      expect(nav.tutorials).toEqual([]);
      expect(nav.examples).toEqual([]);
      expect(nav.qualnames).toEqual([]);
      expect(nav.toc).toEqual([]);
      expect(nav.logoDataUrl).toBeNull();
    });

    it("rebuilds when the bundle is re-ingested", async () => {
      // The ingest may run in another process (split deployment), so the
      // cache must notice a new `bundles` row rather than rely on a hook.
      const pkg = "pkg-reingest",
        ver = "1.0";
      const gen = { value: 1 as number | null };
      const backends = backendsAt(dir, gen);
      await mkdir(join(dir, pkg, ver, "docs"), { recursive: true });
      await writeFile(join(dir, pkg, ver, "docs", "first"), "x");
      expect((await loadBundleNav(backends, pkg, ver)).docs.map((e) => e.name)).toEqual(["first"]);

      await writeFile(join(dir, pkg, ver, "docs", "second"), "x");
      // Same generation: served from the cache.
      expect((await loadBundleNav(backends, pkg, ver)).docs.map((e) => e.name)).toEqual(["first"]);

      gen.value = 2;
      const names = (await loadBundleNav(backends, pkg, ver)).docs.map((e) => e.name).sort();
      expect(names).toEqual(["first", "second"]);
    });
  });
});
