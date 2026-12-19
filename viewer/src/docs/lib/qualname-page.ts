// View-model for the qualname page (`pages/[pkg]/[ver]/[...slug].astro`).
//
// Pulls the assembly logic out of the Astro frontmatter so the page itself
// is a flat template over typed data. Three responsibilities:
//
//   1. Decide which `_content` sections to render and in what order.
//   2. Unwrap `example_section_data` (a Section that's separate from
//      `_content["Examples"]`) into a flat children list.
//   3. Resolve and bucket backrefs from the graph store into same-package
//      vs cross-package rows.

import {
  sectionTitleText,
  type IngestedDoc,
  type IRNode,
  type SectionNode,
  compareVersionsDesc,
} from "../../shared/lib/ir-reader.ts";
import { linkForRef } from "../../shared/lib/links.ts";
import type { RefTuple } from "../../shared/lib/graph.ts";

export interface RenderSection {
  title: string;
  section: SectionNode;
}

export interface ExampleSection {
  title: string;
  children: SectionNode["children"];
}

export interface BackrefRow {
  url: string;
  label: string;
  key: string;
  /** Package name for cross-package rows; undefined for same-package rows. */
  pkg?: string;
}

export interface QualnamePageView {
  sections: RenderSection[];
  arbitrary: SectionNode[];
  exampleSection: ExampleSection | null;
  /** `SeeAlsoItem` nodes (name + descriptions); rendered as a definition list. */
  seeAlso: IRNode[];
  internalBackrefs: BackrefRow[];
  externalBackrefs: BackrefRow[];
}

/**
 * Iterate `_content` keys in source order. Prefer `_ordered_sections` (which
 * carries the order discovered at gen time) and append any `_content` keys
 * that didn't make it into the ordered list, just in case.
 */
function renderOrder(doc: IngestedDoc): string[] {
  const ordered = doc._ordered_sections ?? [];
  const contentKeys = Object.keys(doc._content ?? {});
  return [
    ...ordered.filter((k) => contentKeys.includes(k)),
    ...contentKeys.filter((k) => !ordered.includes(k)),
  ];
}

function nonEmptySections(doc: IngestedDoc): RenderSection[] {
  const out: RenderSection[] = [];
  for (const key of renderOrder(doc)) {
    const s = doc._content?.[key] as SectionNode | undefined;
    if (!s) continue;
    if (!Array.isArray(s.children) || s.children.length === 0) continue;
    out.push({ title: key, section: s });
  }
  return out;
}

function unwrapExampleSection(doc: IngestedDoc): ExampleSection | null {
  const es = doc.example_section_data as SectionNode | null | undefined;
  if (!es) return null;
  const kids = Array.isArray(es.children) ? es.children : [];
  if (kids.length === 0) return null;
  // `es.title` is now a tuple of inline nodes; an empty tuple is the
  // common "no heading" case. Fall back to the static label so the
  // <h2> on the Examples block stays meaningful.
  const titleText = sectionTitleText(es);
  return { title: titleText || "Examples", children: kids };
}

// PEP 440 pre-release / dev patterns (mirrors version-utils.ts).
// Inlined here to avoid pulling that module's heavier imports.
const _PRE_RE = /(a|alpha|b|beta|rc)\d*$/i;
const _DEV_RE = /\.dev\d*$/i;

function isPreRelease(ver: string): boolean {
  return _PRE_RE.test(ver) || _DEV_RE.test(ver);
}

/**
 * Filter backrefs to keep only the latest linking version per source package.
 * For each unique (pkg, kind, path), keep only the row with the highest version
 * among all versions that actually link here. Rows with wildcard versions ("?" or "*")
 * are always kept since their version cannot be determined.
 *
 * When a mix of stable and pre-release versions link to the same target, the
 * latest stable version is preferred. Pre-release-only groups fall back to the
 * latest pre-release (same as before this change, just no stable alternative).
 */
function filterToLatestVersionPerPkg(backrefs: readonly RefTuple[]): RefTuple[] {
  // Group by (pkg, kind, path) → list of versions
  const byKey = new Map<string, RefTuple[]>();
  for (const b of backrefs) {
    const key = `${b.pkg}/${b.kind}/${b.path}`;
    const arr = byKey.get(key) ?? [];
    arr.push(b);
    byKey.set(key, arr);
  }

  const filtered: RefTuple[] = [];
  for (const [, items] of byKey) {
    // Separate wildcard versions (always keep) from real versions
    const wildcards = items.filter((b) => b.ver === "?" || b.ver === "*");
    const realVersions = items.filter((b) => b.ver !== "?" && b.ver !== "*");

    // Keep all wildcard entries as-is
    filtered.push(...wildcards);

    if (realVersions.length > 0) {
      // Prefer stable over pre-release when selecting the "latest" linker.
      const stable = realVersions.filter((b) => !isPreRelease(b.ver));
      const candidates = stable.length > 0 ? stable : realVersions;
      candidates.sort((a, b) => compareVersionsDesc(a.ver, b.ver));
      filtered.push(candidates[0]!);
    }
  }
  return filtered;
}

function bucketBackrefs(
  backrefs: readonly RefTuple[],
  ownPkg: string
): { internal: BackrefRow[]; external: BackrefRow[] } {
  const filtered = filterToLatestVersionPerPkg(backrefs);
  const internal: BackrefRow[] = [];
  const external: BackrefRow[] = [];
  const seen = new Set<string>();
  for (const b of filtered) {
    const url = linkForRef(b);
    if (!url) continue;
    const key = `${b.pkg}/${b.ver}/${b.kind}/${b.path}`;
    if (seen.has(key)) continue;
    seen.add(key);
    if (b.pkg === ownPkg) {
      internal.push({ url, label: b.path, key });
    } else {
      external.push({ url, label: b.path, key, pkg: b.pkg });
    }
  }
  return { internal, external };
}

export function buildQualnamePageView(
  doc: IngestedDoc,
  backrefs: readonly RefTuple[],
  ownPkg: string
): QualnamePageView {
  const { internal, external } = bucketBackrefs(backrefs, ownPkg);
  return {
    sections: nonEmptySections(doc),
    arbitrary: Array.isArray(doc.arbitrary) ? doc.arbitrary : [],
    exampleSection: unwrapExampleSection(doc),
    seeAlso: Array.isArray(doc.see_also) ? doc.see_also.filter((i): i is IRNode => i != null) : [],
    internalBackrefs: internal,
    externalBackrefs: external,
  };
}
