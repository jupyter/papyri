// Guards the Docker deployment's persistence contract: every piece of state
// that cannot be rebuilt must live under a path docker-compose mounts as a
// volume, or it is silently wiped on every container recreate.
import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";

const repo = path.resolve(import.meta.dirname, "..", "..");
const dockerfile = readFileSync(path.join(repo, "viewer", "Dockerfile"), "utf8");
const compose = readFileSync(path.join(repo, "docker-compose.yaml"), "utf8");

function envValue(name: string): string | undefined {
  const m = dockerfile.match(new RegExp(`^ENV\\s+${name}=(\\S+)`, "m"));
  return m?.[1];
}

/** Container-side mount points of the compose `viewer` service's volumes. */
function mountedPaths(): string[] {
  return [...compose.matchAll(/^\s*-\s*[\w.-]+:(\/[^\s:]*)/gm)].map((m) => m[1]);
}

function isUnderVolume(p: string): boolean {
  return mountedPaths().some((mnt) => p === mnt || p.startsWith(mnt.replace(/\/$/, "") + "/"));
}

describe("Docker persistence", () => {
  it("mounts a data volume", () => {
    expect(mountedPaths()).toContain("/data");
  });

  it("keeps the ingest store on the volume", () => {
    const dir = envValue("PAPYRI_INGEST_DIR");
    expect(dir).toBeDefined();
    expect(isUnderVolume(dir!)).toBe(true);
  });

  it("keeps the auth DB on the volume", () => {
    const db = envValue("PAPYRI_AUTH_DB");
    expect(db, "PAPYRI_AUTH_DB must be set, or auth.db lands in ~/.papyri").toBeDefined();
    expect(isUnderVolume(db!)).toBe(true);
  });
});
