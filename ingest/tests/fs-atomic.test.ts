/**
 * Tests for the atomic file writes behind the raw archive and the blob store:
 * a write that fails part-way must leave the previous file untouched.
 */
import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { writeFileAtomic } from "../src/fs-atomic.ts";
import { FsBlobStore, FsRawStore } from "../src/index.ts";

const bytes = (s: string) => new TextEncoder().encode(s);

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "papyri-atomic-"));
});
afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

describe("writeFileAtomic", () => {
  it("creates and replaces, leaving no temp file", async () => {
    const target = join(dir, "sub", "file");
    await writeFileAtomic(dir, target, "one");
    await writeFileAtomic(dir, target, "two", { durable: true });
    expect(readFileSync(target, "utf8")).toBe("two");
    expect(readdirSync(join(dir, "_tmp"))).toEqual([]);
  });

  it("keeps the old file and cleans up when the write fails", async () => {
    const target = join(dir, "file");
    writeFileSync(target, "old");
    // Not writable data: fails after the temp file was opened.
    await expect(writeFileAtomic(dir, target, 42 as never)).rejects.toThrow();
    expect(readFileSync(target, "utf8")).toBe("old");
    expect(readdirSync(join(dir, "_tmp"))).toEqual([]);
  });
});

describe("stores after a crash mid-write", () => {
  it("never writes into the archived file itself", async () => {
    const raw = new FsRawStore(dir);
    await raw.put("pkg", "1.0", bytes("good"));
    // Block the temp directory: a put that wrote in place would still succeed.
    rmSync(join(dir, "_tmp"), { recursive: true });
    writeFileSync(join(dir, "_tmp"), "");
    await expect(raw.put("pkg", "1.0", bytes("bad"))).rejects.toThrow();
    expect(await raw.get("pkg", "1.0")).toEqual(bytes("good"));
  });

  it("does not list a leftover temp file as a blob or an archive", async () => {
    mkdirSync(join(dir, "_tmp"));
    writeFileSync(join(dir, "_tmp", "leftover"), "partial");
    const blobs = new FsBlobStore(dir);
    const raw = new FsRawStore(dir);
    await blobs.put({ module: "pkg", version: "1.0", kind: "docs", path: "a" }, bytes("x"));
    await raw.put("pkg", "1.0", bytes("y"));
    expect(await blobs.list("pkg/1.0/")).toEqual(["pkg/1.0/docs/a"]);
    expect(await raw.list()).toEqual([{ pkg: "pkg", ver: "1.0" }]);
  });
});
