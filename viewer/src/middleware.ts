import { defineMiddleware } from "astro:middleware";
import { getAuthDb, SESSION_COOKIE } from "./lib/auth-db.ts";
import {
  ADMIN_ONLY_PREFIXES,
  ADMIN_ROLE_PREFIXES,
  AUTH_REQUIRED_PREFIXES,
  PUBLIC_PREFIXES,
  matchesAny,
} from "./lib/route-access.ts";
import { crossOriginWriteBlocked, decideRole, docsCacheControl, roleConfig } from "./lib/role.ts";

// First gate for every request; route tiers live in lib/route-access.ts.
// Admin handlers re-check with requireAdmin()/requireAdminPage() (lib/auth.ts)
// so authorization does not hinge on this prefix list alone.

export const onRequest = defineMiddleware(async (context, next) => {
  const { pathname } = context.url;
  const cfg = roleConfig();
  const method = context.request.method;

  // Split deployment (lib/role.ts): each process serves only its own routes.
  const decision = decideRole(cfg, context.url, method, ADMIN_ROLE_PREFIXES);
  if (decision.kind === "redirect") return context.redirect(decision.to, 302);
  if (decision.kind === "not-found") return new Response("Not found", { status: 404 });

  if (cfg.role === "docs") {
    // The docs role is anonymous by construction: it never resolves a session
    // (lib/auth.ts returns no user), so its responses are the same for every
    // visitor and a proxy may cache them.
    const response = await next();
    const cacheable =
      (method === "GET" || method === "HEAD") &&
      response.status === 200 &&
      !response.headers.has("Cache-Control") &&
      !response.headers.has("Set-Cookie");
    if (!cacheable) return response;
    try {
      response.headers.set("Cache-Control", docsCacheControl());
      return response;
    } catch {
      // Immutable headers (e.g. a proxied fetch() response): copy them.
      const copy = new Response(response.body, response);
      copy.headers.set("Cache-Control", docsCacheControl());
      return copy;
    }
  }

  if (
    crossOriginWriteBlocked(cfg, {
      method,
      origin: context.request.headers.get("Origin"),
      hasAuthorization: context.request.headers.has("Authorization"),
      hasSessionCookie: context.cookies.has(SESSION_COOKIE),
    })
  ) {
    return new Response(JSON.stringify({ error: "Cross-origin request refused" }), {
      status: 403,
      headers: { "Content-Type": "application/json" },
    });
  }

  // Public routes bypass all auth checks.
  if (matchesAny(PUBLIC_PREFIXES, pathname)) {
    return next();
  }

  // Admin-only and signed-in-user routes both require an active, unexpired
  // session. We validate the token against the auth store (not just its
  // presence) so a stale, forged, or revoked cookie is rejected.
  const adminOnly = matchesAny(ADMIN_ONLY_PREFIXES, pathname);
  if (adminOnly || matchesAny(AUTH_REQUIRED_PREFIXES, pathname)) {
    const token = context.cookies.get(SESSION_COOKIE)?.value;
    const user = token ? (await getAuthDb()).resolveSession(token) : null;
    const isApi = pathname.startsWith("/api/");
    if (!user) {
      // API callers receive a JSON 403 instead of an HTML redirect.
      if (isApi) {
        return new Response(JSON.stringify({ error: "Authentication required" }), {
          status: 403,
          headers: { "Content-Type": "application/json" },
        });
      }
      return context.redirect("/login");
    }
    // Admin-only routes additionally require the admin role. A signed-in but
    // non-admin user is forbidden (API) or bounced to the bundle index (page).
    if (adminOnly && !user.is_admin) {
      if (isApi) {
        return new Response(JSON.stringify({ error: "Admin privileges required" }), {
          status: 403,
          headers: { "Content-Type": "application/json" },
        });
      }
      return context.redirect("/");
    }
  }

  // Everything else (docs, bundle index, text search, …) is open to guests.
  return next();
});
