import { describe, it, expect } from "vitest";
import { mountPointFor, resolveAuthDbLocation } from "../src/console/lib/auth-db-location.ts";

const base = { home: "/root", mountPoints: null as string[] | null };

describe("mountPointFor", () => {
  it("picks the longest containing mount", () => {
    expect(mountPointFor("/data/x", ["/", "/data", "/data/x/y"])).toBe("/data");
    expect(mountPointFor("/data", ["/", "/data"])).toBe("/data");
  });

  it("does not match on a bare prefix", () => {
    expect(mountPointFor("/database", ["/", "/data"])).toBe("/");
  });
});

describe("resolveAuthDbLocation", () => {
  it("uses the home default when PAPYRI_AUTH_DB is unset", () => {
    const loc = resolveAuthDbLocation({ ...base, env: {}, inContainer: false });
    expect(loc).toEqual({ path: "/root/.papyri/auth.db", isDefault: true, warning: null });
  });

  it("does not warn outside a container", () => {
    const loc = resolveAuthDbLocation({ ...base, env: {}, inContainer: false });
    expect(loc.warning).toBeNull();
  });

  it("warns in a container when the DB is on the root filesystem", () => {
    const loc = resolveAuthDbLocation({
      ...base,
      env: {},
      inContainer: true,
      mountPoints: ["/", "/data", "/etc/hosts"],
    });
    expect(loc.warning).toMatch(/not on a mounted volume/);
  });

  it("warns when PAPYRI_AUTH_DB is set but its volume is missing", () => {
    const loc = resolveAuthDbLocation({
      ...base,
      env: { PAPYRI_AUTH_DB: "/data/auth.db" },
      inContainer: true,
      mountPoints: ["/", "/etc/hosts"],
    });
    expect(loc.isDefault).toBe(false);
    expect(loc.warning).toMatch(/\/data\/auth\.db/);
  });

  it("is quiet when the DB is on a mounted volume", () => {
    const loc = resolveAuthDbLocation({
      ...base,
      env: { PAPYRI_AUTH_DB: "/data/auth.db" },
      inContainer: true,
      mountPoints: ["/", "/data"],
    });
    expect(loc.warning).toBeNull();
  });

  it("falls back to the unset check when mounts are unreadable", () => {
    const unset = resolveAuthDbLocation({ ...base, env: {}, inContainer: true });
    expect(unset.warning).toMatch(/PAPYRI_AUTH_DB is not set/);
    const set = resolveAuthDbLocation({
      ...base,
      env: { PAPYRI_AUTH_DB: "/data/auth.db" },
      inContainer: true,
    });
    expect(set.warning).toBeNull();
  });
});
