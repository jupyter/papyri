// SSR endpoint: load / list external (intersphinx) inventories.
//
// External linking lets papyri bundles link *to* projects that do NOT
// publish a DocBundle (numpy, the Python stdlib, …). An admin registers such
// a project by pointing this endpoint at its Sphinx `objects.inv`; the viewer
// then resolves otherwise-unresolved cross-package refs to real external URLs
// at render time (see viewer/src/docs/lib/xref.ts).
//
// POST /api/inventory
//   body: { "name": "numpy", "base_url": "https://numpy.org/doc/stable/",
//           "inventory_url"?: "<url to objects.inv>" }
//   Fetches + parses objects.inv, replaces the project's stored objects.
//   Response: { ok, project, version, count }.
//
// GET /api/inventory
//   Lists registered external projects with object counts.
//
// Auth: admin only — every handler calls requireAdmin() (console/lib/auth.ts) on top of
// the middleware's admin-tier gate.

import type { APIRoute } from "astro";
import { parseObjectsInv, registerProject, storeInventory, unloadProject } from "papyri-ingest";
import { getBackends } from "../../../../shared/lib/backends.ts";
import { respond } from "../../../../shared/lib/api-utils.ts";
import { requireAdmin } from "../../../lib/auth.ts";
import { safeFetch, UnsafeUrlError } from "../../../lib/safe-fetch.ts";

export const prerender = false;

const SAFE_NAME = /^[a-zA-Z0-9][a-zA-Z0-9._\-+]*$/;

function isHttpUrl(s: string): boolean {
  try {
    const u = new URL(s);
    return u.protocol === "http:" || u.protocol === "https:";
  } catch {
    return false;
  }
}

export const POST: APIRoute = async ({ request, cookies }) => {
  const denied = await requireAdmin(cookies);
  if (denied) return denied;
  let body: {
    name?: unknown;
    base_url?: unknown;
    inventory_url?: unknown;
    register_only?: unknown;
  };
  try {
    body = await request.json();
  } catch {
    return respond({ ok: false, error: "invalid JSON body" }, 400);
  }

  const name = body.name;
  const baseUrl = body.base_url;
  if (typeof name !== "string" || !SAFE_NAME.test(name)) {
    return respond({ ok: false, error: `invalid project name: ${JSON.stringify(name)}` }, 400);
  }
  if (typeof baseUrl !== "string" || !isHttpUrl(baseUrl)) {
    return respond({ ok: false, error: "base_url must be an http(s) URL" }, 400);
  }

  // Stage the (name, base_url) pair without fetching, so the admin UI can keep
  // a reusable list and load each entry on demand instead of re-typing URLs.
  if (body.register_only === true) {
    try {
      const { graphDb } = await getBackends();
      await registerProject(graphDb, { name, baseUrl });
    } catch (err) {
      return respond({ ok: false, error: `register failed: ${err}` }, 500);
    }
    return respond({ ok: true, project: name, registered: true });
  }

  const invUrl =
    typeof body.inventory_url === "string" && body.inventory_url
      ? body.inventory_url
      : new URL("objects.inv", baseUrl.endsWith("/") ? baseUrl : baseUrl + "/").toString();
  if (!isHttpUrl(invUrl)) {
    return respond({ ok: false, error: "inventory_url must be an http(s) URL" }, 400);
  }

  // safeFetch re-checks every redirect hop against private/reserved
  // addresses; plain fetch would follow a 302 to e.g. 169.254.169.254.
  let bytes: Uint8Array;
  try {
    const res = await safeFetch(invUrl, { headers: { "User-Agent": "papyri-viewer" } });
    if (!res.ok) {
      return respond({ ok: false, error: `fetch ${invUrl} failed: HTTP ${res.status}` }, 502);
    }
    bytes = new Uint8Array(await res.arrayBuffer());
  } catch (err) {
    if (err instanceof UnsafeUrlError) {
      return respond({ ok: false, error: `Inventory URL rejected: ${err.message}` }, 400);
    }
    return respond({ ok: false, error: `fetch ${invUrl} failed: ${err}` }, 502);
  }

  let parsed: Awaited<ReturnType<typeof parseObjectsInv>>;
  try {
    parsed = await parseObjectsInv(bytes);
  } catch (err) {
    // Parser errors can quote the fetched body (e.g. its first line); keep
    // that server-side so the endpoint never echoes arbitrary response bytes.
    console.warn(`[inventory] parse of ${invUrl} failed: ${String(err)}`);
    return respond({ ok: false, error: "parse failed: response is not a Sphinx objects.inv" }, 422);
  }

  let backends: Awaited<ReturnType<typeof getBackends>>;
  try {
    backends = await getBackends();
  } catch (err) {
    return respond({ ok: false, error: `failed to open backends: ${err}` }, 500);
  }

  let count: number;
  try {
    count = await storeInventory(backends.graphDb, {
      name,
      baseUrl,
      version: parsed.version,
      objects: parsed.objects,
    });
  } catch (err) {
    return respond({ ok: false, error: `store failed: ${err}` }, 500);
  }

  return respond({ ok: true, project: name, version: parsed.version, count });
};

// DELETE /api/inventory
//   body: { "name": "numpy", "objects_only"?: true }
//   Default: drops the project and all its objects. With objects_only=true,
//   *unloads* — clears the objects but keeps the (name, base_url) row so it can
//   be re-loaded without re-typing. Either way cross-package refs into it
//   revert to unresolved. Same admin auth as POST/GET.
export const DELETE: APIRoute = async ({ request, cookies }) => {
  const denied = await requireAdmin(cookies);
  if (denied) return denied;
  let body: { name?: unknown; objects_only?: unknown };
  try {
    body = await request.json();
  } catch {
    return respond({ ok: false, error: "invalid JSON body" }, 400);
  }
  const name = body.name;
  if (typeof name !== "string" || !SAFE_NAME.test(name)) {
    return respond({ ok: false, error: `invalid project name: ${JSON.stringify(name)}` }, 400);
  }

  let backends: Awaited<ReturnType<typeof getBackends>>;
  try {
    backends = await getBackends();
  } catch (err) {
    return respond({ ok: false, error: `failed to open backends: ${err}` }, 500);
  }

  if (body.objects_only === true) {
    try {
      await unloadProject(backends.graphDb, { name });
    } catch (err) {
      return respond({ ok: false, error: `unload failed: ${err}` }, 500);
    }
    return respond({ ok: true, project: name, unloaded: true });
  }

  try {
    // Delete objects first, then the project row — explicit rather than relying
    // on ON DELETE CASCADE, which needs PRAGMA foreign_keys=ON (off by default
    // in SQLite).
    await backends.graphDb.batch([
      { sql: "DELETE FROM external_objects WHERE project=?", params: [name] },
      { sql: "DELETE FROM external_projects WHERE name=?", params: [name] },
    ]);
  } catch (err) {
    return respond({ ok: false, error: `delete failed: ${err}` }, 500);
  }

  return respond({ ok: true, project: name });
};

interface ProjectRow {
  name: string;
  base_url: string;
  version: string | null;
  fetched_at: number | null;
  objects: number;
}

export const GET: APIRoute = async ({ cookies }) => {
  const denied = await requireAdmin(cookies);
  if (denied) return denied;
  let backends: Awaited<ReturnType<typeof getBackends>>;
  try {
    backends = await getBackends();
  } catch (err) {
    return respond({ ok: false, error: `failed to open backends: ${err}` }, 500);
  }

  const rows = await backends.graphDb.all<ProjectRow>(
    "SELECT p.name, p.base_url, p.version, p.fetched_at, COUNT(o.name) AS objects " +
      "FROM external_projects p LEFT JOIN external_objects o ON o.project = p.name " +
      "GROUP BY p.name, p.base_url, p.version, p.fetched_at ORDER BY p.name"
  );
  return respond({ ok: true, projects: rows });
};
