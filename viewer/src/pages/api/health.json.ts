// SSR liveness and readiness probe.
//
// Opens the storage backends before answering. In the admin (or single)
// process that creates and migrates the graph DB, so a fresh volume is
// ready as soon as this probe passes; in the docs process it confirms the
// admin process has done so. docker-compose.split.yaml gates the docs
// service on the admin service's healthcheck for that reason.
//
// Response: { ok: true } (200), or { ok: false, error } (503).

import type { APIRoute } from "astro";
import { getBackends } from "../../lib/backends.ts";

export const prerender = false;

export const GET: APIRoute = async () => {
  let body: { ok: boolean; error?: string } = { ok: true };
  let status = 200;
  try {
    await getBackends();
  } catch (err) {
    body = { ok: false, error: err instanceof Error ? err.message : String(err) };
    status = 503;
  }
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    },
  });
};
