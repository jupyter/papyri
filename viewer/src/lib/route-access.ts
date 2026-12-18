// Route access tiers, shared by `middleware.ts` (the first gate) and the
// tests that check every admin-tier route also authorizes in its own handler
// (`requireAdmin` / `requireAdminPage` in `lib/auth.ts`). Kept free of
// `astro:*` imports so plain Vitest can load it.

// Routes that must remain reachable without a session (login form, auth
// endpoints, bundle upload). Any new pre-auth route needs an entry here.
// `/api/bundle` is the upload endpoint hit by `papyri upload`; it carries
// its own bearer-token check and must stay reachable without a session cookie.
// `/api/oidc/audience` is read by `papyri upload` before it has any
// credential at all (it needs the audience to mint the OIDC token), so it
// stays public; the rest of `/api/oidc` is session-gated below.
export const PUBLIC_PREFIXES = [
  "/login",
  "/api/auth/",
  "/api/bundle",
  "/api/oidc/audience",
] as const;

// Routes restricted to admins. Everything not listed here (and not in
// PUBLIC_PREFIXES or AUTH_REQUIRED_PREFIXES) is accessible to guests so they
// can browse docs without logging in.
//
// Admin-only routes are computationally expensive (full corpus walks), carry
// destructive write operations, or manage accounts / project membership;
// guests and non-admin users have no need for them. These require a session
// whose user has `is_admin` set — checked here AND again inside each handler,
// so a route rename that slips out of this list fails closed.
export const ADMIN_ONLY_PREFIXES = [
  "/admin",
  "/nodes",
  "/ir-stats",
  "/api/nodes.json",
  "/api/ir-stats.json",
  "/api/clear",
  "/api/clear-raw",
  "/api/reingest",
  "/api/inventory",
  "/api/stats",
  "/api/users",
  "/api/projects",
] as const;

// Routes any signed-in user may reach but guests may not — self-service
// account management (change password, mint/revoke personal upload tokens).
// These require a session but NOT admin.
// `/api/oidc` (bar the public audience route above) manages a project's
// trusted publishers; the endpoint itself enforces admin-or-member.
// `/my-projects` lists the caller's projects and their bundles, and
// `/api/delete-bundle` and `/api/bundle-visibility` let a project member (or
// an admin) delete or hide one version; the endpoints enforce admin-or-member
// via requireProjectAccess (lib/auth.ts).
export const AUTH_REQUIRED_PREFIXES = [
  "/settings",
  "/my-projects",
  "/api/account",
  "/api/oidc",
  "/api/delete-bundle",
  "/api/bundle-visibility",
] as const;

/**
 * True when `pathname` equals `prefix`, `prefix + "/"`, or any deeper path.
 * A trailing slash on `prefix` is ignored, so `/api/auth/` covers
 * `/api/auth/login`.
 */
export function matchesPrefix(prefix: string, pathname: string): boolean {
  const p = prefix.endsWith("/") ? prefix.slice(0, -1) : prefix;
  return pathname === p || pathname === p + "/" || pathname.startsWith(p + "/");
}

export function matchesAny(prefixes: readonly string[], pathname: string): boolean {
  return prefixes.some((p) => matchesPrefix(p, pathname));
}

/**
 * Every prefix in an auth tier. In a split deployment these all belong to
 * the admin role (`lib/role.ts`), along with the heavy public routes listed
 * there.
 */
export const ADMIN_ROLE_PREFIXES: readonly string[] = [
  ...PUBLIC_PREFIXES,
  ...ADMIN_ONLY_PREFIXES,
  ...AUTH_REQUIRED_PREFIXES,
];
