// SSR endpoint: list or unlist one bundle version.
//
// An unlisted version is left out of the bundle list, the version picker and
// "latest", but its pages still render with a banner when reached by direct
// URL, so links keep working. Visibility is one field of the version's
// maintainer settings, stored in the raw archive's metadata (it survives a
// reingest) and mirrored into the graph DB (setVersionSettings in
// papyri-ingest).
//
// Method: POST ?pkg=<pkg>&ver=<ver>&visibility=<listed|unlisted>
// Auth:   an admin, or a member of the project named by `pkg` — the handler
//         calls requireProjectAccess() (console/lib/auth.ts) on top of the middleware's
//         signed-in-tier gate.
// Response: JSON { ok, visibility }; 404 when the version is not in the raw
// archive.

import type { APIRoute } from "astro";
import { setVersionSettings, type Visibility } from "papyri-ingest";
import { getBackends } from "../../../../shared/lib/backends.ts";
import { respond } from "../../../../shared/lib/api-utils.ts";
import { requireProjectAccess } from "../../../lib/auth.ts";
import { withBundleLock } from "../../../lib/bundle-lock.ts";

export const prerender = false;

const VISIBILITIES: readonly Visibility[] = ["listed", "unlisted"];

export const POST: APIRoute = async ({ url, cookies }) => {
  const pkg = url.searchParams.get("pkg");
  const ver = url.searchParams.get("ver");
  const visibility = url.searchParams.get("visibility") as Visibility | null;
  if (!pkg || !ver || !visibility || !VISIBILITIES.includes(visibility)) {
    return respond(
      { ok: false, error: "pkg, ver and visibility=listed|unlisted are required" },
      400
    );
  }
  const denied = await requireProjectAccess(cookies, pkg);
  if (denied) return denied;
  const backends = await getBackends();
  // Visibility is the only setting so far; merge here once there are more.
  const found = await withBundleLock(pkg, ver, () =>
    setVersionSettings(backends, pkg, ver, { visibility })
  );
  if (!found) {
    return respond({ ok: false, error: `${pkg} ${ver} is not in the raw archive` }, 404);
  }
  return respond({ ok: true, visibility });
};
