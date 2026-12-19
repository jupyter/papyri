// SSR endpoint: live list of ingested bundles.
// Queries the bundles table on every hit so newly uploaded bundles appear
// without a server restart. Unlisted versions are left out.

import type { APIRoute } from "astro";
import { listBundlesFromDb } from "../../../shared/lib/ir-reader.ts";
import { getBackends } from "../../../shared/lib/backends.ts";

export const prerender = false;

export const GET: APIRoute = async () => {
  const { graphDb } = await getBackends();
  const bundles = await listBundlesFromDb(graphDb);
  const body = JSON.stringify({
    bundles: bundles.filter((b) => !b.unlisted).map((b) => ({ pkg: b.pkg, version: b.version })),
  });
  return new Response(body, {
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    },
  });
};
