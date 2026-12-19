// In-handler admin authorization (console/lib/auth.ts). These helpers must reject a
// request on their own, without relying on middleware.ts having run.
import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import type { AstroCookies, AstroGlobal } from "astro";

const dir = mkdtempSync(path.join(tmpdir(), "papyri-require-admin-"));
process.env.PAPYRI_AUTH_DB = path.join(dir, "auth.db");
process.env.PAPYRI_DEV_SEED = "0";
delete process.env.PAPYRI_USERNAME;
delete process.env.PAPYRI_PASSWORD;

const { getAuthDb, SESSION_COOKIE } = await import("../src/console/lib/auth-db.ts");
const { requireAdmin, requireAdminPage, requireProjectAccess } = await import("../src/console/lib/auth.ts");

function cookies(token?: string): AstroCookies {
  return {
    get: (name: string) => (name === SESSION_COOKIE && token ? { value: token } : undefined),
  } as unknown as AstroCookies;
}

function astro(token?: string): AstroGlobal {
  return {
    cookies: cookies(token),
    redirect: (to: string) => new Response(null, { status: 302, headers: { Location: to } }),
  } as unknown as AstroGlobal;
}

let adminToken: string;
let userToken: string;
let expiredToken: string;

beforeAll(async () => {
  const auth = await getAuthDb();
  const admin = await auth.createUser("root", "admin-password", true);
  const user = await auth.createUser("alice", "user-password", false);
  adminToken = auth.createSession(admin.id).token;
  userToken = auth.createSession(user.id).token;
  // alice maintains numpy, not scipy.
  auth.addMember(auth.createProject("numpy").id, user.id);
  auth.createProject("scipy");
  expiredToken = auth.createSession(admin.id, -1).token;
});

afterAll(() => {
  rmSync(dir, { recursive: true, force: true });
});

describe("requireAdmin (API routes)", () => {
  it("rejects a request without a session cookie", async () => {
    const res = await requireAdmin(cookies());
    expect(res?.status).toBe(403);
    expect(await res?.json()).toMatchObject({ ok: false, error: "Authentication required" });
  });

  it("rejects an unknown session token", async () => {
    expect((await requireAdmin(cookies("not-a-real-token")))?.status).toBe(403);
  });

  it("rejects an expired admin session", async () => {
    expect((await requireAdmin(cookies(expiredToken)))?.status).toBe(403);
  });

  it("rejects a signed-in non-admin", async () => {
    const res = await requireAdmin(cookies(userToken));
    expect(res?.status).toBe(403);
    expect(await res?.json()).toMatchObject({ error: "Admin privileges required" });
  });

  it("lets an admin through", async () => {
    expect(await requireAdmin(cookies(adminToken))).toBeNull();
  });
});

describe("requireAdminPage (admin pages)", () => {
  it("redirects guests to /login", async () => {
    const res = await requireAdminPage(astro());
    expect(res?.status).toBe(302);
    expect(res?.headers.get("Location")).toBe("/login");
  });

  it("redirects non-admins to /", async () => {
    expect((await requireAdminPage(astro(userToken)))?.headers.get("Location")).toBe("/");
  });

  it("lets an admin through", async () => {
    expect(await requireAdminPage(astro(adminToken))).toBeNull();
  });
});

describe("requireProjectAccess (per-project bundle actions)", () => {
  it("rejects a request without a session cookie", async () => {
    expect((await requireProjectAccess(cookies(), "numpy"))?.status).toBe(403);
  });

  it("lets a member act on their project", async () => {
    expect(await requireProjectAccess(cookies(userToken), "numpy")).toBeNull();
  });

  it("rejects a member acting on another project", async () => {
    const res = await requireProjectAccess(cookies(userToken), "scipy");
    expect(res?.status).toBe(403);
    expect(await res?.json()).toMatchObject({ error: "Not a member of project scipy" });
  });

  it("matches the project name case-sensitively, like uploads", async () => {
    expect((await requireProjectAccess(cookies(userToken), "NumPy"))?.status).toBe(403);
  });

  it("lets an admin act on any project", async () => {
    expect(await requireProjectAccess(cookies(adminToken), "scipy")).toBeNull();
  });
});
