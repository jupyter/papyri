// Routing between the docs and admin processes of a split deployment.
import { describe, it, expect, afterEach } from "vitest";
import {
  crossOriginWriteBlocked,
  decideRole,
  parseRoleConfig,
  resetRoleConfig,
  routeOwner,
  siteOrigin,
  type RoleConfig,
} from "../src/lib/role.ts";
import { ADMIN_ROLE_PREFIXES, matchesPrefix } from "../src/lib/route-access.ts";

const DOCS = "https://papyri.dev";
const ADMIN = "https://admin.papyri.dev";
const docs: RoleConfig = { role: "docs", docsOrigin: DOCS, adminOrigin: ADMIN };
const admin: RoleConfig = { role: "admin", docsOrigin: DOCS, adminOrigin: ADMIN };
const all: RoleConfig = { role: "all", docsOrigin: null, adminOrigin: null };

const owner = (p: string) => routeOwner(p, ADMIN_ROLE_PREFIXES);
const decide = (cfg: RoleConfig, path: string, method = "GET") =>
  decideRole(cfg, new URL(path, "http://internal:4321"), method, ADMIN_ROLE_PREFIXES);

describe("parseRoleConfig", () => {
  it("defaults to a single process serving everything", () => {
    expect(parseRoleConfig({})).toEqual(all);
    expect(parseRoleConfig({ PAPYRI_ROLE: "all", PAPYRI_DOCS_ORIGIN: DOCS })).toEqual(all);
    expect(parseRoleConfig({ PAPYRI_DOCS_ORIGIN: "papyri.dev" })).toEqual(all);
  });

  it("normalizes origins", () => {
    const cfg = parseRoleConfig({
      PAPYRI_ROLE: "docs",
      PAPYRI_DOCS_ORIGIN: "https://papyri.dev/",
      PAPYRI_ADMIN_ORIGIN: "https://admin.papyri.dev/some/path",
    });
    expect(cfg).toEqual(docs);
  });

  it("fails closed on misconfiguration", () => {
    expect(() => parseRoleConfig({ PAPYRI_ROLE: "doc" })).toThrow(/PAPYRI_ROLE/);
    expect(() => parseRoleConfig({ PAPYRI_ROLE: "docs", PAPYRI_DOCS_ORIGIN: DOCS })).toThrow(
      /PAPYRI_ADMIN_ORIGIN/
    );
    expect(() =>
      parseRoleConfig({ PAPYRI_ROLE: "admin", PAPYRI_DOCS_ORIGIN: DOCS, PAPYRI_ADMIN_ORIGIN: DOCS })
    ).toThrow(/differ/);
    expect(() =>
      parseRoleConfig({ PAPYRI_ROLE: "admin", PAPYRI_DOCS_ORIGIN: "papyri.dev", PAPYRI_ADMIN_ORIGIN: ADMIN })
    ).toThrow(/not a URL/);
  });
});

describe("routeOwner", () => {
  it.each([
    "/login",
    "/settings",
    "/my-projects",
    "/admin",
    "/admin/users",
    "/api/auth/login",
    "/api/auth/passkey/login-verify",
    "/api/bundle",
    "/api/oidc/audience",
    "/api/oidc/publishers",
    "/api/reingest",
    "/api/delete-bundle",
    "/api/bundle-visibility",
    "/api/account/tokens",
    "/nodes/",
    "/ir-stats/",
    "/api/ir-stats.json",
    "/project/numpy/2.0/validate",
    "/project/numpy/latest/backref-validate",
  ])("%s belongs to admin", (p) => {
    expect(owner(p)).toBe("admin");
  });

  it.each([
    "/",
    "/project/numpy/",
    "/project/numpy/diff",
    "/project/numpy/2.0/",
    "/project/numpy/latest/numpy.linalg.norm",
    "/project/numpy/2.0/docs/user/index/",
    "/project/numpy/2.0/examples/foo/",
    "/project/numpy/2.0/images/",
    "/project/numpy/2.0/search.json",
    "/project/nodes/2.0/",
    "/project/validate/2.0/numpy.validate",
    "/assets/project/numpy/2.0/fig.png",
    "/api/bundles.json",
    "/api/search.json",
    "/api/numpy/2.0/raw.json",
    "/api/bundlesxyz",
    // Pages that render bundle content never live on the admin host.
    "/project/numpy/2.0/nodes/",
    "/project/numpy/2.0/nodes/Math/",
    "/api/numpy/2.0/nodes.json",
    "/project/text-search/2.0/",
  ])("%s belongs to docs", (p) => {
    expect(owner(p)).toBe("docs");
  });

  it.each([
    "/text-search/",
    "/api/text-search.json",
    "/project/numpy/2.0/text-search/",
    "/api/numpy/2.0/text-search.json",
  ])("%s belongs to no split role", (p) => {
    expect(owner(p)).toBe("none");
  });

  it.each(["/_astro/x.js", "/_server-islands/InlineMemberDoc", "/api/health.json"])(
    "%s is shared",
    (p) => {
      expect(owner(p)).toBe("shared");
    }
  );
});

describe("decideRole", () => {
  it("serves everything in a single process", () => {
    expect(decide(all, "/admin")).toEqual({ kind: "serve" });
    expect(decide(all, "/project/numpy/2.0/")).toEqual({ kind: "serve" });
  });

  it("serves each role's own routes", () => {
    expect(decide(docs, "/project/numpy/2.0/")).toEqual({ kind: "serve" });
    expect(decide(admin, "/api/bundle", "PUT")).toEqual({ kind: "serve" });
    expect(decide(docs, "/_server-islands/X")).toEqual({ kind: "serve" });
    expect(decide(admin, "/_server-islands/X")).toEqual({ kind: "serve" });
  });

  it("redirects GETs to the other role's origin, keeping the query", () => {
    expect(decide(docs, "/login")).toEqual({ kind: "redirect", to: `${ADMIN}/login` });
    expect(decide(docs, "/admin/users?page=2")).toEqual({
      kind: "redirect",
      to: `${ADMIN}/admin/users?page=2`,
    });
    expect(decide(admin, "/project/numpy/2.0/", "HEAD")).toEqual({
      kind: "redirect",
      to: `${DOCS}/project/numpy/2.0/`,
    });
  });

  it("sends the admin host's root to the account page", () => {
    expect(decide(admin, "/")).toEqual({ kind: "redirect", to: "/settings" });
  });

  it("serves text search from neither split role, only a single process", () => {
    expect(decide(docs, "/text-search/?q=norm")).toEqual({ kind: "not-found" });
    expect(decide(admin, "/text-search/?q=norm")).toEqual({ kind: "not-found" });
    expect(decide(docs, "/api/numpy/2.0/text-search.json")).toEqual({ kind: "not-found" });
    expect(decide(all, "/text-search/")).toEqual({ kind: "serve" });
  });

  it("refuses other methods on the wrong role", () => {
    expect(decide(docs, "/api/bundle", "PUT")).toEqual({ kind: "not-found" });
    expect(decide(docs, "/api/reingest", "POST")).toEqual({ kind: "not-found" });
    expect(decide(docs, "/api/auth/login", "POST")).toEqual({ kind: "not-found" });
  });
});

describe("crossOriginWriteBlocked", () => {
  const req = (
    method: string,
    origin: string | null,
    hasSessionCookie: boolean,
    hasAuthorization = false
  ) => ({ method, origin, hasSessionCookie, hasAuthorization });

  it("refuses writes from another origin on admin", () => {
    expect(crossOriginWriteBlocked(admin, req("POST", DOCS, true))).toBe(true);
    // Login CSRF: no cookie yet, but a docs-page script must not log the
    // visitor into another account.
    expect(crossOriginWriteBlocked(admin, req("POST", DOCS, false))).toBe(true);
    expect(crossOriginWriteBlocked(admin, req("DELETE", null, true))).toBe(true);
  });

  it("allows same-origin writes, reads, bearer uploads and other roles", () => {
    expect(crossOriginWriteBlocked(admin, req("POST", ADMIN, true))).toBe(false);
    expect(crossOriginWriteBlocked(admin, req("GET", DOCS, true))).toBe(false);
    expect(crossOriginWriteBlocked(admin, req("PUT", null, false))).toBe(false);
    expect(crossOriginWriteBlocked(admin, req("PUT", "https://ci.example", false, true))).toBe(
      false
    );
    expect(crossOriginWriteBlocked(all, req("POST", "https://evil.example", true))).toBe(false);
  });
});

describe("siteOrigin", () => {
  const saved = { ...process.env };
  afterEach(() => {
    process.env = { ...saved };
    resetRoleConfig();
  });

  it("uses the role's origin in a split, ignoring a baked-in PAPYRI_SITE", () => {
    process.env.PAPYRI_ROLE = "admin";
    process.env.PAPYRI_DOCS_ORIGIN = DOCS;
    process.env.PAPYRI_ADMIN_ORIGIN = ADMIN;
    process.env.PAPYRI_SITE = DOCS;
    resetRoleConfig();
    expect(siteOrigin()).toBe(ADMIN);
  });

  it("is PAPYRI_SITE in a single process", () => {
    delete process.env.PAPYRI_ROLE;
    process.env.PAPYRI_SITE = "https://other.example";
    process.env.PAPYRI_DOCS_ORIGIN = "not a url";
    resetRoleConfig();
    expect(siteOrigin()).toBe("https://other.example");
  });

  it("is null in a single process without PAPYRI_SITE", () => {
    delete process.env.PAPYRI_ROLE;
    delete process.env.PAPYRI_SITE;
    resetRoleConfig();
    expect(siteOrigin()).toBeNull();
  });
});

describe("matchesPrefix", () => {
  it("ignores a trailing slash on the prefix", () => {
    expect(matchesPrefix("/api/auth/", "/api/auth/login")).toBe(true);
    expect(matchesPrefix("/api/auth/", "/api/auth")).toBe(true);
    expect(matchesPrefix("/api/auth/", "/api/authx")).toBe(false);
  });
});
