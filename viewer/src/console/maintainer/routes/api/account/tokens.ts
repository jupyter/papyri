// SSR endpoint: a signed-in user manages their own personal upload tokens.
//
// GET    /api/account/tokens   — list the caller's tokens (never the secret).
// POST   /api/account/tokens   — mint one. body: { name?, ttlDays?, project? }.
//                                The plaintext secret is returned ONCE here.
// DELETE /api/account/tokens   — revoke one. body: { id }.
//
// Auth: resolves the caller from their session cookie (any logged-in user
// manages their own tokens — not an admin action). The route is in
// middleware.ts's signed-in tier, but we re-check here so the endpoint
// is safe regardless of middleware wiring.
//
// A token authorizes `papyri upload` for any project its owner is a member of
// (admins: any project). Authority is resolved live from membership at upload
// time, so a token does not need re-issuing when assignments change. A token
// may optionally be scoped to a single `project` at creation, narrowing it to
// just that project (the caller must already be able to upload it).

import type { APIRoute } from "astro";
import { getAuthDb, SESSION_COOKIE } from "../../../../lib/auth-db.ts";
import { respond } from "../../../../../shared/lib/api-utils.ts";

export const prerender = false;

// Cap on token lifetime requests, mirroring a sane upper bound (5 years).
const MAX_TTL_DAYS = 365 * 5;

async function requireUser(cookies: { get(name: string): { value: string } | undefined }) {
  const token = cookies.get(SESSION_COOKIE)?.value;
  const auth = await getAuthDb();
  const user = token ? auth.resolveSession(token) : null;
  return { auth, user };
}

// Projects the caller may scope a token to: an admin may scope to any project,
// everyone else to the projects they are a member of.
function scopableProjects(
  auth: Awaited<ReturnType<typeof getAuthDb>>,
  user: { id: number; is_admin: boolean }
): string[] {
  return user.is_admin ? auth.listProjects().map((p) => p.name) : auth.listUserProjects(user.id);
}

export const GET: APIRoute = async ({ cookies }) => {
  const { auth, user } = await requireUser(cookies);
  if (!user) return respond({ ok: false, error: "authentication required" }, 401);
  return respond({
    ok: true,
    tokens: auth.listUploadTokens(user.id),
    projects: scopableProjects(auth, user),
    is_admin: user.is_admin,
  });
};

export const POST: APIRoute = async ({ request, cookies }) => {
  const { auth, user } = await requireUser(cookies);
  if (!user) return respond({ ok: false, error: "authentication required" }, 401);

  let body: { name?: unknown; ttlDays?: unknown; project?: unknown };
  try {
    body = await request.json();
  } catch {
    return respond({ ok: false, error: "invalid JSON body" }, 400);
  }

  let name: string | null = null;
  if (body.name !== undefined && body.name !== null) {
    if (typeof body.name !== "string" || body.name.length > 64) {
      return respond({ ok: false, error: "name must be a string of at most 64 chars" }, 400);
    }
    name = body.name.trim() || null;
  }

  let ttlSeconds: number | null = null;
  if (body.ttlDays !== undefined && body.ttlDays !== null) {
    const d = body.ttlDays;
    if (typeof d !== "number" || !Number.isInteger(d) || d <= 0 || d > MAX_TTL_DAYS) {
      return respond(
        { ok: false, error: `ttlDays must be an integer between 1 and ${MAX_TTL_DAYS}` },
        400
      );
    }
    ttlSeconds = d * 24 * 60 * 60;
  }

  // Optional single-project scope. The project must exist and the caller must
  // already be allowed to upload it, so scoping can only narrow, never widen,
  // the user's standing authority.
  let projectId: number | null = null;
  if (body.project !== undefined && body.project !== null && body.project !== "") {
    if (typeof body.project !== "string") {
      return respond({ ok: false, error: "project must be a string" }, 400);
    }
    const project = auth.getProjectByName(body.project);
    if (!project) {
      return respond({ ok: false, error: `no such project "${body.project}"` }, 400);
    }
    if (!auth.canUserUploadProject(user.id, project.name)) {
      return respond(
        { ok: false, error: `not authorized to scope a token to "${project.name}"` },
        403
      );
    }
    projectId = project.id;
  }

  const { token, secret } = auth.createUploadToken(user.id, name, ttlSeconds, projectId);
  // `secret` is returned exactly once — the client must store it now.
  return respond({ ok: true, token, secret }, 201);
};

export const DELETE: APIRoute = async ({ request, cookies }) => {
  const { auth, user } = await requireUser(cookies);
  if (!user) return respond({ ok: false, error: "authentication required" }, 401);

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

  // Scoped to the caller, so a user can only revoke their own tokens.
  const revoked = auth.revokeUploadToken(id, user.id);
  if (!revoked) {
    return respond({ ok: false, error: "no such token" }, 404);
  }
  return respond({ ok: true });
};
