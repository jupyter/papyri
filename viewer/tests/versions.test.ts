import { describe, it, expect } from "vitest";
import { dirname } from "node:path";
import { fileURLToPath } from "node:url";
import Database from "better-sqlite3";
import { applyMigrations, SqliteGraphDb } from "papyri-ingest";
import { listIngestedPackages } from "../src/shared/lib/ir-reader.ts";
import {
  classifyVersionString,
  compareVersionsDesc,
  isFinalRelease,
  parseVersion,
  pickLatest,
} from "../src/shared/lib/versions.ts";

const sortDesc = (vs: string[]) => [...vs].sort(compareVersionsDesc);

describe("compareVersionsDesc", () => {
  it("orders release candidates of a newer version above older releases", () => {
    expect(sortDesc(["0.0.8", "0.0.11rc1", "0.0.10", "0.0.9"])).toEqual([
      "0.0.11rc1",
      "0.0.10",
      "0.0.9",
      "0.0.8",
    ]);
  });

  it("follows PEP 440 for dev, pre, final, post and local", () => {
    const ordered = [
      "1.1",
      "1.0.post1",
      "1.0+local.2",
      "1.0+local.1",
      "1.0",
      "1.0rc1",
      "1.0rc1.dev0",
      "1.0b2",
      "1.0a1",
      "1.0.dev1",
      "1.0.dev0",
      "0.9",
    ];
    expect(sortDesc([...ordered].reverse())).toEqual(ordered);
  });

  it("orders numeric segments numerically", () => {
    expect(sortDesc(["9.2.0", "9.10.0", "9.20.0.dev"])).toEqual(["9.20.0.dev", "9.10.0", "9.2.0"]);
  });

  it("puts strings that are not versions last", () => {
    expect(sortDesc(["main", "1.0", "0.1"])).toEqual(["1.0", "0.1", "main"]);
  });
});

describe("classification", () => {
  it.each([
    ["9.20.0.dev", "dev"],
    ["2.0.0.dev0+git20260907.41eeb59", "dev"],
    ["0.26.1rc0.dev0+git20260530.b607368ff", "dev"],
    ["0.0.11rc1", "pre"],
    ["2.0b1", "pre"],
    ["7.0.1", "release"],
    ["1.0.post2", "release"],
    ["1.0+local", "release"],
    ["not-a-version", "dev"],
  ] as const)("%s is %s", (ver, kind) => {
    expect(classifyVersionString(ver)).toBe(kind);
    expect(isFinalRelease(ver)).toBe(kind === "release");
  });

  it("parses the epoch and normalises spellings", () => {
    expect(parseVersion("1!2.0-ALPHA.3")).toMatchObject({
      epoch: 1,
      release: [2, 0],
      pre: { kind: "a", n: 3 },
    });
  });
});

describe("pickLatest", () => {
  it("skips dev and pre-releases when a final release exists", () => {
    expect(pickLatest(sortDesc(["9.19.1", "9.20.0.dev", "9.20.0rc1", "9.2.0"]))).toBe("9.19.1");
  });

  it("falls back to the newest version without a final release", () => {
    expect(pickLatest(sortDesc(["2.0.0.dev0", "2.0.0.dev1"]))).toBe("2.0.0.dev1");
  });
});

describe("listIngestedPackages", () => {
  it("resolves latest to the newest final release, not a dev or rc build", async () => {
    const db = new Database(":memory:");
    const sentinel = import.meta.resolve("papyri-ingest/migrations/0001_init.sql");
    applyMigrations(db as never, dirname(fileURLToPath(sentinel)));
    const insert = db.prepare(
      "INSERT INTO bundles (module, version, bundle_size_bytes, ingested_at) VALUES (?, ?, 0, 0)"
    );
    for (const v of ["9.2.0", "9.19.1", "9.20.0.dev", "9.20.0rc1"]) insert.run("IPython", v);
    insert.run("scipy", "2.0.0.dev0+git20260907.41eeb59");
    const packages = await listIngestedPackages(new SqliteGraphDb(db as never));
    expect(packages).toEqual([
      {
        pkg: "IPython",
        versions: ["9.20.0rc1", "9.20.0.dev", "9.19.1", "9.2.0"],
        latest: "9.19.1",
      },
      {
        pkg: "scipy",
        versions: ["2.0.0.dev0+git20260907.41eeb59"],
        latest: "2.0.0.dev0+git20260907.41eeb59",
      },
    ]);
    db.close();
  });
});
