import type { AstroCookies, AstroGlobal } from "astro";
import { getAuthDb, SESSION_COOKIE, type PublicUser } from "./auth-db.ts";
import { respond } from "../../shared/lib/api-utils.ts";
import { currentRole } from "../../shared/lib/role.ts";

/**
 * Resolve a session cookie to its user (validated, expiry enforced), or null.
 * Always null in the docs role: that process is anonymous by construction
 * (its pages are cached and shared), never opens the auth DB, and serves no
 * route that needs a user.
 */
async function resolveCookieUser(cookies: AstroCookies): Promise<PublicUser | null> {
  if (currentRole() === "docs") return null;
  const token = cookies.get(SESSION_COOKIE)?.value;
  if (!token) return null;
  return (await getAuthDb()).resolveSession(token);
}

/**
 * Resolve the current request's session cookie to its user, or null. Unlike a
 * bare cookie-presence check, this validates the token against the auth store
 * and enforces expiry, so a stale or forged cookie resolves to null.
 */
export async function getSessionUser(astro: AstroGlobal): Promise<PublicUser | null> {
  return resolveCookieUser(astro.cookies);
}

export async function isAuthenticated(astro: AstroGlobal): Promise<boolean> {
  return (await getSessionUser(astro)) !== null;
}

/**
 * In-handler authorization for admin API routes. Returns null when the
 * session belongs to an admin, otherwise the 403 JSON response to send:
 *
 *   const denied = await requireAdmin(cookies);
 *   if (denied) return denied;
 *
 * `middleware.ts` already gates these routes by path prefix; this second check
 * makes each handler safe regardless of middleware wiring, so a route rename
 * that moves out of console/admin/routes fails closed instead of exposing
 * account management or destructive operations.
 */
export async function requireAdmin(cookies: AstroCookies): Promise<Response | null> {
  const user = await resolveCookieUser(cookies);
  if (!user) return respond({ ok: false, error: "Authentication required" }, 403);
  if (!user.is_admin) return respond({ ok: false, error: "Admin privileges required" }, 403);
  return null;
}

/**
 * Page counterpart of `requireAdmin`: null for an admin, otherwise a redirect
 * (to `/login` for guests, to `/` for signed-in non-admins), matching the
 * middleware. Use at the top of an admin page's frontmatter:
 *
 *   const denied = await requireAdminPage(Astro);
 *   if (denied) return denied;
 */
export async function requireAdminPage(astro: AstroGlobal): Promise<Response | null> {
  const user = await resolveCookieUser(astro.cookies);
  if (!user) return astro.redirect("/login");
  if (!user.is_admin) return astro.redirect("/");
  return null;
}

/**
 * In-handler authorization for routes that act on one project's bundles.
 * Returns null when the session belongs to an admin or to a member of
 * `project`, otherwise the 403 JSON response to send. Membership is the same
 * check as upload rights (`canUserUploadProject`): whoever may publish a
 * version may also remove it. `project` is compared byte-for-byte with the
 * bundle's module name, as uploads are.
 */
export async function requireProjectAccess(
  cookies: AstroCookies,
  project: string
): Promise<Response | null> {
  const user = await resolveCookieUser(cookies);
  if (!user) return respond({ ok: false, error: "Authentication required" }, 403);
  if (!(await getAuthDb()).canUserUploadProject(user.id, project)) {
    return respond({ ok: false, error: `Not a member of project ${project}` }, 403);
  }
  return null;
}
