// Where a route lives decides who serves it and who may see it.
//
// Routes are not in `src/pages/`. Each area below holds a file-based route
// tree with the usual Astro conventions (`index`, `[param]`, `[...rest]`,
// `.json.ts` endpoints); `folder-routes.ts` registers every file with
// `injectRoute` and hands the resulting table to the middleware. Moving a
// file between areas is how a route changes host or access tier: there is
// no prefix list to keep in step.
//
//   docs/routes                public docs: rendered bundle content, served by
//                              the docs process, never by the admin host
//   shared/routes              served by both processes (health check)
//   local/routes               served only by a single process (`all`, local
//                              dev): too heavy for either split role
//   console/public/routes      admin host, no session needed (login, upload)
//   console/maintainer/routes  admin host, any signed-in user; per-project
//                              checks happen in the handler
//   console/admin/routes       admin host, `is_admin` only
//
// Kept free of `astro:*` and `node:*` imports so the middleware, the
// integration and plain Vitest can all load it.

/** Which process of a split deployment serves a route. */
export type Owner = "docs" | "admin" | "shared" | "none";

/** Who may reach a route, checked by the middleware and again in handlers. */
export type Tier = "public" | "signed-in" | "admin";

export interface RouteArea {
  /** Directory under `src/`. */
  dir: string;
  owner: Owner;
  tier: Tier;
}

export const ROUTE_AREAS: readonly RouteArea[] = [
  { dir: "docs/routes", owner: "docs", tier: "public" },
  { dir: "shared/routes", owner: "shared", tier: "public" },
  { dir: "local/routes", owner: "none", tier: "public" },
  { dir: "console/public/routes", owner: "admin", tier: "public" },
  { dir: "console/maintainer/routes", owner: "admin", tier: "signed-in" },
  { dir: "console/admin/routes", owner: "admin", tier: "admin" },
];

export interface RouteEntry {
  /** Astro route pattern, e.g. `/project/[pkg]/[ver]/[...slug]`. */
  pattern: string;
  /** Source file, relative to `src/`. */
  file: string;
  owner: Owner;
  tier: Tier;
}

const ROUTE_FILE = /\.(astro|ts)$/;

/**
 * The route a source file (relative to `src/`, `/`-separated) defines, or
 * null when it is not in a route area or is not a route file. Files and
 * directories starting with `_` are skipped, as in `src/pages/`.
 */
export function routeEntryFor(file: string): RouteEntry | null {
  const area = ROUTE_AREAS.find((a) => file.startsWith(a.dir + "/"));
  if (!area || !ROUTE_FILE.test(file)) return null;
  const rel = file.slice(area.dir.length + 1);
  if (rel.split("/").some((seg) => seg.startsWith("_"))) return null;
  const noExt = rel.replace(ROUTE_FILE, "");
  const path = noExt.replace(/(^|\/)index$/, "");
  return { pattern: "/" + path, file, owner: area.owner, tier: area.tier };
}

// Astro's precedence, simplified to what the route trees use: per segment a
// static name beats a `[param]`, which beats a `[...rest]`.
function segmentRank(seg: string): number {
  if (seg.startsWith("[...")) return 2;
  if (seg.includes("[")) return 1;
  return 0;
}

function compileSegment(seg: string): string {
  // `[param]` may sit inside a segment (`[name].json`); escape the rest.
  return seg
    .split(/(\[[^\]]+\])/)
    .map((part) => (part.startsWith("[") ? "[^/]+" : part.replace(/[.*+?^${}()|\\]/g, "\\$&")))
    .join("");
}

function compile(pattern: string): RegExp {
  const segs = pattern.split("/").filter(Boolean);
  let re = "";
  for (const seg of segs) {
    // A rest parameter also matches zero segments.
    re += seg.startsWith("[...") ? "(?:/.*)?" : "/" + compileSegment(seg);
  }
  return new RegExp("^" + (re || "") + "/?$");
}

export interface RouteTable {
  entries: readonly RouteEntry[];
  match(pathname: string): RouteEntry | null;
}

/** Build a matcher over `entries`, most specific route first. */
export function buildRouteTable(entries: readonly RouteEntry[]): RouteTable {
  const ranked = [...entries]
    .map((e) => ({ e, segs: e.pattern.split("/").filter(Boolean), re: compile(e.pattern) }))
    .sort((a, b) => {
      const n = Math.max(a.segs.length, b.segs.length);
      for (let i = 0; i < n; i++) {
        // A missing segment ranks after any present one at the same depth.
        const ra = i < a.segs.length ? segmentRank(a.segs[i]) : 3;
        const rb = i < b.segs.length ? segmentRank(b.segs[i]) : 3;
        if (ra !== rb) return ra - rb;
      }
      return 0;
    });
  return {
    entries,
    match(pathname: string): RouteEntry | null {
      const p = pathname === "/" ? "/" : pathname;
      for (const r of ranked) if (r.re.test(p)) return r.e;
      return null;
    },
  };
}
