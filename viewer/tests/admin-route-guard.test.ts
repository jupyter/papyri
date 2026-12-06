// Every route in an admin-only tier must authorize inside its own handler,
// not just through middleware.ts's prefix list: a rename that drops a route
// out of ADMIN_ONLY_PREFIXES must not silently expose it. This walks
// src/pages, maps each file to its URL, and checks admin-tier files call
// requireAdmin (API endpoints, once per exported method) or requireAdminPage
// (Astro pages).
import { describe, it, expect } from "vitest";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { ADMIN_ONLY_PREFIXES, matchesAny } from "../src/lib/route-access.ts";

const pagesDir = path.resolve(import.meta.dirname, "..", "src", "pages");

function* walk(dir: string): Generator<string> {
  for (const ent of readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) yield* walk(p);
    else if (/\.(ts|astro)$/.test(ent.name)) yield p;
  }
}

/** URL path a page file serves, e.g. api/users.ts → /api/users. */
function routeOf(file: string): string {
  const rel = path.relative(pagesDir, file).split(path.sep).join("/");
  const noExt = rel.replace(/\.(ts|astro)$/, "");
  const route = "/" + noExt.replace(/(^|\/)index$/, "");
  return route === "/" ? route : route.replace(/\/$/, "");
}

const adminFiles = [...walk(pagesDir)].filter((f) => matchesAny(ADMIN_ONLY_PREFIXES, routeOf(f)));

describe("admin routes authorize in-handler", () => {
  it("finds the admin routes", () => {
    const routes = adminFiles.map(routeOf);
    for (const r of ["/admin", "/admin/users", "/api/users", "/api/projects/members", "/nodes"]) {
      expect(routes).toContain(r);
    }
  });

  it.each(adminFiles.map((f) => [routeOf(f), f]))("%s", (_route, file) => {
    const src = readFileSync(file, "utf8");
    if (file.endsWith(".astro")) {
      expect(src).toMatch(
        /const denied = await requireAdminPage\(Astro\);\s*if \(denied\) return denied;/
      );
    } else {
      const methods = src.match(/^export const (GET|POST|PUT|PATCH|DELETE): APIRoute/gm) ?? [];
      const guards =
        src.match(
          /const denied = await requireAdmin\(cookies\);\s*if \(denied\) return denied;/g
        ) ?? [];
      expect(methods.length).toBeGreaterThan(0);
      expect(guards.length).toBe(methods.length);
    }
  });
});
