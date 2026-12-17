// Process roles for the split deployment: one image, two processes.
//
//   PAPYRI_ROLE=docs   public, read-only rendering. Never reads the session
//                      cookie, opens the graph DB read-only, runs no
//                      migrations, and marks responses cacheable so a caching
//                      reverse proxy can sit in front of it.
//   PAPYRI_ROLE=admin  everything that writes or burns CPU: login, accounts,
//                      the admin panel, `PUT /api/bundle`, reingest, and the
//                      routes that walk a whole bundle or the whole corpus
//                      per request (text search, validate, node browsers).
//   unset / "all"      one process serving everything (local dev, static
//                      builds, single-container deployments).
//
// Each process only serves the routes its role owns. A GET for a route the
// other role owns is redirected to that role's origin, so relative links keep
// working across the two hosts; any other method gets a 404.
//
// Kept free of `astro:*` imports so plain Vitest can load it.

import { matchesAny } from "./route-access.ts";

export type Role = "all" | "docs" | "admin";

const ROLES: readonly Role[] = ["all", "docs", "admin"];

export interface RoleConfig {
  role: Role;
  /** Canonical origin of the docs process (`https://papyri.dev`), or null in "all". */
  docsOrigin: string | null;
  /** Canonical origin of the admin process (`https://admin.papyri.dev`), or null in "all". */
  adminOrigin: string | null;
}

function parseOrigin(name: string, value: string | undefined): string | null {
  const v = value?.trim();
  if (!v) return null;
  let url: URL;
  try {
    url = new URL(v);
  } catch {
    throw new Error(`${name}=${JSON.stringify(v)} is not a URL`);
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") {
    throw new Error(`${name} must be an http(s) origin, got ${JSON.stringify(v)}`);
  }
  return url.origin;
}

/**
 * Read the role configuration from `env`. Throws on a misconfiguration
 * rather than guessing: an unknown role, or a split role without both
 * origins, would otherwise serve the wrong surface or redirect nowhere.
 */
export function parseRoleConfig(env: Record<string, string | undefined>): RoleConfig {
  const raw = env.PAPYRI_ROLE?.trim() || "all";
  if (!ROLES.includes(raw as Role)) {
    throw new Error(`PAPYRI_ROLE must be one of ${ROLES.join(", ")}; got ${JSON.stringify(raw)}`);
  }
  const role = raw as Role;
  const docsOrigin = parseOrigin("PAPYRI_DOCS_ORIGIN", env.PAPYRI_DOCS_ORIGIN);
  const adminOrigin = parseOrigin("PAPYRI_ADMIN_ORIGIN", env.PAPYRI_ADMIN_ORIGIN);
  if (role === "all") return { role, docsOrigin: null, adminOrigin: null };
  if (!docsOrigin || !adminOrigin) {
    throw new Error(`PAPYRI_ROLE=${role} needs both PAPYRI_DOCS_ORIGIN and PAPYRI_ADMIN_ORIGIN`);
  }
  if (docsOrigin === adminOrigin) {
    throw new Error("PAPYRI_DOCS_ORIGIN and PAPYRI_ADMIN_ORIGIN must differ");
  }
  return { role, docsOrigin, adminOrigin };
}

let _config: RoleConfig | null = null;

/** This process's role configuration, read once from `process.env`. */
export function roleConfig(): RoleConfig {
  if (!_config) _config = parseRoleConfig(process.env);
  return _config;
}

/** Test hook: forget the memoized configuration. */
export function resetRoleConfig(): void {
  _config = null;
}

export function currentRole(): Role {
  return roleConfig().role;
}

/**
 * This process's own canonical external origin: `PAPYRI_SITE` when set,
 * otherwise the origin its role serves. Passkey RP binding and the OIDC
 * audience key off this, so in a split deployment they bind to the admin
 * host (where login and upload live) without extra configuration.
 */
export function siteOrigin(): string | null {
  const site = process.env.PAPYRI_SITE?.trim();
  if (site) return site;
  const { role, docsOrigin, adminOrigin } = roleConfig();
  if (role === "docs") return docsOrigin;
  if (role === "admin") return adminOrigin;
  return null;
}

// ---------------------------------------------------------------------------
// Route ownership
// ---------------------------------------------------------------------------

/**
 * Path prefixes owned by the admin role, beyond the auth tiers of
 * `route-access.ts` (which are admin-owned in full). These are public pages
 * and endpoints that walk a whole bundle or the whole corpus per request.
 */
export const ADMIN_HEAVY_PREFIXES = ["/text-search", "/api/text-search.json"] as const;

// Per-bundle routes that walk the whole bundle on every request:
//   /project/<pkg>/<ver>/{validate,backref-validate,nodes,text-search}
//   /api/<pkg>/<ver>/{text-search,nodes}.json
const ADMIN_HEAVY_PATTERNS: readonly RegExp[] = [
  /^\/project\/[^/]+\/[^/]+\/(validate|backref-validate|nodes|text-search)(\/|$)/,
  /^\/api\/[^/]+\/[^/]+\/(text-search|nodes)\.json$/,
];

/** Routes both roles serve: build output and Astro internals. */
const SHARED_PREFIXES = ["/_astro", "/_server-islands", "/api/health.json"] as const;

export type Owner = "docs" | "admin" | "shared";

/** Which role owns `pathname`. Everything not admin-owned is docs. */
export function routeOwner(pathname: string, adminPrefixes: readonly string[]): Owner {
  if (matchesAny(SHARED_PREFIXES, pathname)) return "shared";
  if (matchesAny(adminPrefixes, pathname)) return "admin";
  if (matchesAny(ADMIN_HEAVY_PREFIXES, pathname)) return "admin";
  if (ADMIN_HEAVY_PATTERNS.some((re) => re.test(pathname))) return "admin";
  return "docs";
}

export type RoleDecision =
  { kind: "serve" } | { kind: "redirect"; to: string } | { kind: "not-found" };

/**
 * What a process with configuration `cfg` does with a request for
 * `url` / `method`. `adminPrefixes` is the union of the auth tiers in
 * `route-access.ts` (passed in so this stays a pure function).
 */
export function decideRole(
  cfg: RoleConfig,
  url: URL,
  method: string,
  adminPrefixes: readonly string[]
): RoleDecision {
  if (cfg.role === "all") return { kind: "serve" };
  const owner = routeOwner(url.pathname, adminPrefixes);
  if (owner === "shared" || owner === cfg.role) return { kind: "serve" };
  // The admin host's home is the account page (any signed-in user; guests
  // get bounced to /login). Not /admin: requireAdminPage sends non-admins to
  // `/`, which would loop.
  if (cfg.role === "admin" && url.pathname === "/") return { kind: "redirect", to: "/settings" };
  if (method !== "GET" && method !== "HEAD") return { kind: "not-found" };
  const origin = owner === "admin" ? cfg.adminOrigin : cfg.docsOrigin;
  assert(origin !== null);
  return { kind: "redirect", to: origin + url.pathname + url.search };
}

function assert(cond: boolean): asserts cond {
  if (!cond) throw new Error("role invariant violated");
}

/**
 * Absolute URL of `path` on the admin host, or `path` itself when there is
 * no split. Use for links from docs-rendered pages to admin routes, to save
 * the redirect hop.
 */
export function adminHref(path: string): string {
  const { adminOrigin } = roleConfig();
  return adminOrigin ? adminOrigin + path : path;
}

/** Absolute URL of `path` on the docs host, or `path` itself when there is no split. */
export function docsHref(path: string): string {
  const { docsOrigin } = roleConfig();
  return docsOrigin ? docsOrigin + path : path;
}

// ---------------------------------------------------------------------------
// Request policies
// ---------------------------------------------------------------------------

/**
 * True when a cookie-authenticated write must be refused because it did not
 * come from the admin origin.
 *
 * The session cookie is host-only and `SameSite=Strict`, but on a subdomain
 * split the docs host is *same-site* with the admin host, so SameSite does
 * not stop a script on a docs page (say, a stored XSS in a bundle) from
 * POSTing to the admin API with the admin's cookie. Astro's own origin check
 * is off (the upload endpoint authenticates by bearer token), so this is the
 * CSRF line for session-authenticated writes. Requests without a session
 * cookie (bearer-token upload, login itself) are unaffected.
 */
export function crossOriginWriteBlocked(
  cfg: RoleConfig,
  method: string,
  origin: string | null,
  hasSessionCookie: boolean
): boolean {
  if (cfg.role !== "admin") return false;
  if (method === "GET" || method === "HEAD" || method === "OPTIONS") return false;
  if (!hasSessionCookie) return false;
  return origin !== cfg.adminOrigin;
}

/**
 * `Cache-Control` the docs role puts on successful responses that did not
 * set their own. Pages are shared across users (the docs role never reads
 * the session cookie), so a proxy may store them. The TTL stays short
 * because a re-upload of the same version, or a new version behind
 * `latest`, changes a URL's content in place and nothing purges the proxy.
 * Override with `PAPYRI_DOCS_CACHE_CONTROL`.
 */
export const DEFAULT_DOCS_CACHE_CONTROL =
  "public, max-age=60, s-maxage=300, stale-while-revalidate=3600";

export function docsCacheControl(): string {
  return process.env.PAPYRI_DOCS_CACHE_CONTROL?.trim() || DEFAULT_DOCS_CACHE_CONTROL;
}
