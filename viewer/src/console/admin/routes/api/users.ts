// SSR endpoint: user account management.
//
// GET    /api/users   — list users (id, username, is_admin, must_change_password, created_at).
// POST   /api/users   — create a user. body: { username, password, isAdmin? }.
// PATCH  /api/users   — toggle admin (body: { id, isAdmin }) or reset a user's
//                       password to a temporary one (body: { id, resetPassword: true }).
//                       A reset returns the one-time temporary password and flags
//                       the account so the user is prompted to choose a new one.
// DELETE /api/users   — delete a user. body: { id }.
//
// Auth: admin only — every handler calls requireAdmin() (console/lib/auth.ts) on top of
// the middleware's admin-tier gate. Passwords are hashed with Argon2id in the auth store; this endpoint
// never returns a password hash.

import type { APIRoute } from "astro";
import { getAuthDb, isValidUsername } from "../../../lib/auth-db.ts";
import { respond } from "../../../../shared/lib/api-utils.ts";
import { requireAdmin } from "../../../lib/auth.ts";

export const prerender = false;

export const GET: APIRoute = async ({ cookies }) => {
  const denied = await requireAdmin(cookies);
  if (denied) return denied;
  const auth = await getAuthDb();
  return respond({ ok: true, users: auth.listUsers() });
};

export const POST: APIRoute = async ({ request, cookies }) => {
  const denied = await requireAdmin(cookies);
  if (denied) return denied;
  let body: { username?: unknown; password?: unknown; isAdmin?: unknown };
  try {
    body = await request.json();
  } catch {
    return respond({ ok: false, error: "invalid JSON body" }, 400);
  }

  const { username, password, isAdmin } = body;
  if (!isValidUsername(username)) {
    return respond({ ok: false, error: "invalid username" }, 400);
  }
  if (typeof password !== "string" || password.length < 8) {
    return respond({ ok: false, error: "password must be at least 8 characters" }, 400);
  }
  if (isAdmin !== undefined && typeof isAdmin !== "boolean") {
    return respond({ ok: false, error: "isAdmin must be a boolean" }, 400);
  }

  const auth = await getAuthDb();
  try {
    const user = await auth.createUser(username, password, isAdmin === true);
    return respond({ ok: true, user }, 201);
  } catch (err) {
    // Most likely a UNIQUE violation on username; log server-side, keep the
    // client message generic.
    console.warn(`[auth] createUser failed: ${String(err)}`);
    return respond({ ok: false, error: "could not create user (username may already exist)" }, 409);
  }
};

export const PATCH: APIRoute = async ({ request, cookies }) => {
  const denied = await requireAdmin(cookies);
  if (denied) return denied;
  let body: { id?: unknown; isAdmin?: unknown; resetPassword?: unknown };
  try {
    body = await request.json();
  } catch {
    return respond({ ok: false, error: "invalid JSON body" }, 400);
  }

  const { id, isAdmin, resetPassword } = body;
  if (typeof id !== "number" || !Number.isInteger(id)) {
    return respond({ ok: false, error: "id must be an integer" }, 400);
  }

  const auth = await getAuthDb();

  // Password reset: generate a one-time temporary password and flag the account
  // so the user is prompted to choose their own on next visit to /settings.
  if (resetPassword === true) {
    const reset = await auth.adminResetPassword(id);
    if (!reset.ok) {
      return respond({ ok: false, error: "no such user" }, 404);
    }
    return respond({ ok: true, tempPassword: reset.tempPassword });
  }

  if (typeof isAdmin !== "boolean") {
    return respond({ ok: false, error: "isAdmin must be a boolean" }, 400);
  }

  const result = auth.setAdmin(id, isAdmin);
  if (!result.ok) {
    if (result.reason === "no-user") {
      return respond({ ok: false, error: "no such user" }, 404);
    }
    // last-admin
    return respond({ ok: false, error: "cannot demote the last remaining admin" }, 409);
  }
  return respond({ ok: true, user: auth.getUser(id) });
};

export const DELETE: APIRoute = async ({ request, cookies }) => {
  const denied = await requireAdmin(cookies);
  if (denied) return denied;
  let body: { id?: unknown };
  try {
    body = await request.json();
  } catch {
    return respond({ ok: false, error: "invalid JSON body" }, 400);
  }

  const id = body.id;
  if (typeof id !== "number" || !Number.isInteger(id)) {
    return respond({ ok: false, error: "id must be an integer" }, 400);
  }

  const auth = await getAuthDb();

  // Refuse to delete the last remaining user — that would lock everyone out
  // (fail-closed login means no env fallback to recover with).
  if (auth.userCount() <= 1) {
    return respond({ ok: false, error: "cannot delete the last remaining user" }, 409);
  }
  // Likewise refuse to delete the last admin: a site with only non-admin users
  // can never reach the admin tools again.
  const target = auth.getUser(id);
  if (target?.is_admin && auth.adminCount() <= 1) {
    return respond({ ok: false, error: "cannot delete the last remaining admin" }, 409);
  }

  const deleted = auth.deleteUser(id);
  if (!deleted) {
    return respond({ ok: false, error: "no such user" }, 404);
  }
  return respond({ ok: true });
};
