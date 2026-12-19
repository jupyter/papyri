// Process roles for the split deployment: one image, two processes.
//
//   PAPYRI_ROLE=docs   public, read-only rendering. Never reads the session
//                      cookie, opens the graph DB read-only, runs no
//                      migrations, and marks responses cacheable so a caching
//                      reverse proxy can sit in front of it.
//   PAPYRI_ROLE=admin  everything that writes or needs a session: login,
//                      accounts, the admin panel, `PUT /api/bundle`,
//                      reingest, and the per-bundle validate reports. It
//                      never renders bundle content (user-uploaded HTML next
//                      to the session cookie is an XSS risk): pages that
//                      show rendered IR, such as the per-bundle node browser
//                      and text search, belong to docs.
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
  // A single process ignores the origin variables entirely, so a stray or
  // malformed one cannot take a non-split deployment down.
  if (role === "all") return { role, docsOrigin: null, adminOrigin: null };
  const docsOrigin = parseOrigin("PAPYRI_DOCS_ORIGIN", env.PAPYRI_DOCS_ORIGIN);
  const adminOrigin = parseOrigin("PAPYRI_ADMIN_ORIGIN", env.PAPYRI_ADMIN_ORIGIN);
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
 * This process's own canonical external origin. Passkey RP binding and the
 * OIDC audience key off this. In a split deployment it is the role's origin
 * and `PAPYRI_SITE` is ignored: the image bakes `PAPYRI_SITE` in at build
 * time, and letting it win would bind passkeys on the admin host to the docs
 * origin. In a single process it is `PAPYRI_SITE`, or null when unset.
 */
export function siteOrigin(): string | null {
  const { role, docsOrigin, adminOrigin } = roleConfig();
  if (role === "docs") return docsOrigin;
  if (role === "admin") return adminOrigin;
  return process.env.PAPYRI_SITE?.trim() || null;
}

// ---------------------------------------------------------------------------
// Route ownership
// ---------------------------------------------------------------------------

// Per-bundle validate reports, which walk the whole bundle on every request
// and show only labels and links, never rendered IR:
//   /project/<pkg>/<ver>/{validate,backref-validate}
const ADMIN_VALIDATE_PATTERN = /^\/project\/[^/]+\/[^/]+\/(validate|backref-validate)(\/|$)/;

// Full-text search walks and decodes every blob of a bundle (or of the whole
// corpus) per query. It renders bundle content, so it cannot live on the
// admin host, and it is too heavy for the public docs host until it is
// backed by a precomputed index. A split deployment serves it from neither
// role; a single process ("all", local dev) still does.
const SPLIT_DISABLED_PREFIXES = ["/text-search", "/api/text-search.json"] as const;
const SPLIT_DISABLED_PATTERN =
  /^\/(project\/[^/]+\/[^/]+\/text-search(\/|$)|api\/[^/]+\/[^/]+\/text-search\.json$)/;

/** Routes both roles serve: build output and Astro internals. */
const SHARED_PREFIXES = ["/_astro", "/_server-islands", "/api/health.json"] as const;

export type Owner = "docs" | "admin" | "shared" | "none";

/**
 * Which role owns `pathname`. Everything not admin-owned is docs; "none"
 * means no role of a split deployment serves it.
 */
export function routeOwner(pathname: string, adminPrefixes: readonly string[]): Owner {
  if (matchesAny(SHARED_PREFIXES, pathname)) return "shared";
  if (matchesAny(SPLIT_DISABLED_PREFIXES, pathname)) return "none";
  if (SPLIT_DISABLED_PATTERN.test(pathname)) return "none";
  if (matchesAny(adminPrefixes, pathname)) return "admin";
  if (ADMIN_VALIDATE_PATTERN.test(pathname)) return "admin";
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
  if (owner === "none") return { kind: "not-found" };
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

/** False when this process serves no full-text search (any split role). */
export function textSearchEnabled(): boolean {
  return roleConfig().role === "all";
}

// ---------------------------------------------------------------------------
// Request policies
// ---------------------------------------------------------------------------

/**
 * True when the admin process must refuse a write because it did not come
 * from the admin origin.
 *
 * The session cookie is host-only and `SameSite=Strict`, but on a subdomain
 * split the docs host is *same-site* with the admin host, so SameSite does
 * not stop a script on a docs page (say, a stored XSS in a bundle) from
 * POSTing to the admin API with the admin's cookie, or from logging the
 * visitor into an attacker's account via `/api/auth/login`. Astro's own
 * origin check is off (the upload endpoint authenticates by bearer token),
 * so this is the CSRF line:
 *
 * - a write whose `Origin` is present and not the admin origin is refused;
 * - a write with no `Origin` is refused only when it carries the session
 *   cookie (browsers always send `Origin` on writes; CLI clients may not);
 * - a write with an `Authorization` header is exempt: a page on another
 *   origin cannot attach one without a CORS preflight, which admin never
 *   grants, and `papyri upload` from CI authenticates that way.
 */
export function crossOriginWriteBlocked(
  cfg: RoleConfig,
  req: {
    method: string;
    origin: string | null;
    hasAuthorization: boolean;
    hasSessionCookie: boolean;
  }
): boolean {
  if (cfg.role !== "admin") return false;
  if (req.method === "GET" || req.method === "HEAD" || req.method === "OPTIONS") return false;
  if (req.hasAuthorization) return false;
  if (req.origin !== null) return req.origin !== cfg.adminOrigin;
  return req.hasSessionCookie;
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
