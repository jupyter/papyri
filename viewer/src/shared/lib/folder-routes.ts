// Astro integration: register every route file under the areas of
// `route-areas.ts` with `injectRoute`, and expose the resulting table to the
// middleware as the virtual module `virtual:papyri/routes`.
//
// Build-time only (node:fs). The middleware and pages never import this
// file; they import `route-areas.ts` and the virtual module.

import { readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { AstroIntegration } from "astro";
import { ROUTE_AREAS, routeEntryFor, type RouteEntry } from "./route-areas.ts";

function* walk(dir: string): Generator<string> {
  let ents;
  try {
    ents = readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  for (const ent of ents) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) yield* walk(p);
    else yield p;
  }
}

/** Every route entry under `srcDir`, in a stable order. Throws on a clash. */
export function collectRoutes(srcDir: string): RouteEntry[] {
  const entries: RouteEntry[] = [];
  const seen = new Map<string, string>();
  for (const area of ROUTE_AREAS) {
    for (const abs of walk(path.join(srcDir, area.dir))) {
      const rel = path.relative(srcDir, abs).split(path.sep).join("/");
      const entry = routeEntryFor(rel);
      if (!entry) continue;
      const prev = seen.get(entry.pattern);
      if (prev) throw new Error(`route ${entry.pattern} defined twice: ${prev} and ${rel}`);
      seen.set(entry.pattern, rel);
      entries.push(entry);
    }
  }
  return entries.sort((a, b) => a.file.localeCompare(b.file));
}

const VIRTUAL_ID = "virtual:papyri/routes";
const RESOLVED_ID = "\0" + VIRTUAL_ID;

export default function folderRoutes(): AstroIntegration {
  return {
    name: "papyri-folder-routes",
    hooks: {
      "astro:config:setup": ({ config, injectRoute, updateConfig }) => {
        const srcDir = fileURLToPath(config.srcDir);
        const entries = collectRoutes(srcDir);
        for (const e of entries) {
          injectRoute({ pattern: e.pattern, entrypoint: path.join(srcDir, e.file) });
        }
        const table = JSON.stringify(
          entries.map(({ pattern, file, owner, tier }) => ({ pattern, file, owner, tier }))
        );
        updateConfig({
          vite: {
            plugins: [
              {
                name: "papyri-folder-routes",
                resolveId: (id: string) => (id === VIRTUAL_ID ? RESOLVED_ID : undefined),
                load: (id: string) => (id === RESOLVED_ID ? `export default ${table};` : undefined),
              },
            ],
          },
        });
      },
    },
  };
}
