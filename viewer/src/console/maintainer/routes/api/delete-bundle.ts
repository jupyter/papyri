// SSR endpoint: delete a single bundle (one pkg@ver) from the store.
//
// Removes the bundle's graph rows and processed blobs; with `raw=1` also the
// raw archive entry (otherwise a later reingest brings it back).
//
// Method: POST ?pkg=<pkg>&ver=<ver>[&raw=1]
// Auth:   an admin, or a member of the project named by `pkg` — the handler
//         calls requireProjectAccess() (console/lib/auth.ts) on top of the middleware's
//         signed-in-tier gate. Used by /admin/maintenance and
//         /projects/<pkg>.
// Response: JSON { ok, deletedBlobs, deletedNodes, rawDeleted, elapsed_s }.

import type { APIRoute } from "astro";
import { deleteBundle } from "papyri-ingest";
import { getBackends } from "../../../../shared/lib/backends.ts";
import { respond } from "../../../../shared/lib/api-utils.ts";
import { requireProjectAccess } from "../../../lib/auth.ts";
import { withBundleLock } from "../../../lib/bundle-lock.ts";

export const prerender = false;

export const POST: APIRoute = async ({ url, cookies }) => {
  const startedAt = Date.now();
  const pkg = url.searchParams.get("pkg");
  const ver = url.searchParams.get("ver");
  if (!pkg || !ver) return respond({ ok: false, error: "pkg and ver are required" }, 400);
  const denied = await requireProjectAccess(cookies, pkg);
  if (denied) return denied;
  try {
    const backends = await getBackends();
    const result = await withBundleLock(pkg, ver, () =>
      deleteBundle(backends, pkg, ver, { raw: url.searchParams.get("raw") === "1" })
    );
    return respond({
      ok: true,
      ...result,
      elapsed_s: ((Date.now() - startedAt) / 1000).toFixed(2),
    });
  } catch (err) {
    return respond({ ok: false, error: String(err) }, 500);
  }
};
