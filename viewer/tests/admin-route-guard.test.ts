// Every route in the admin tier must authorize inside its own handler, not
// just through the middleware: a file that moves out of console/admin/routes
// (or a middleware bug) must not silently expose it. This collects the
// admin-tier route files and checks each calls requireAdmin (API endpoints,
// once per exported method) or requireAdminPage (Astro pages).
import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import path from "node:path";
import { collectRoutes } from "../src/shared/lib/folder-routes.ts";

const srcDir = path.resolve(import.meta.dirname, "..", "src");
const adminRoutes = collectRoutes(srcDir).filter((r) => r.tier === "admin");

describe("admin routes authorize in-handler", () => {
  it("finds the admin routes", () => {
    const routes = adminRoutes.map((r) => r.pattern);
    for (const r of ["/admin", "/admin/users", "/api/users", "/api/projects/members", "/nodes"]) {
      expect(routes).toContain(r);
    }
  });

  it.each(adminRoutes.map((r) => [r.pattern, path.join(srcDir, r.file)]))("%s", (_route, file) => {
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
