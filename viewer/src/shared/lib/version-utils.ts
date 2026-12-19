import { isVersionUnlisted, listIngestedPackages, type IngestedPackage } from "./ir-reader.ts";
import { classifyVersionString } from "./versions.ts";
import { linkForDoc, linkForExample, linkForQualname } from "./links.ts";
import type { BlobStore, GraphDb } from "papyri-ingest";

export type VersionStatus =
  | { kind: "latest" }
  | { kind: "old"; latestVersion: string }
  | { kind: "dev"; latestVersion: string | null }
  | { kind: "pre"; latestVersion: string | null }
  | { kind: "unlisted"; latestVersion: string | null };

/**
 * Determine the version status of `ver` for `pkg` relative to the ingested
 * bundle list. Returns `latest` when the version is the newest stable release;
 * `old` with the latest stable version otherwise; `dev`/`pre` for development
 * or pre-release versions (with the latest stable version if one exists).
 */
export async function getVersionStatus(
  graphDb: GraphDb,
  pkg: string,
  ver: string
): Promise<VersionStatus> {
  let packages: IngestedPackage[];
  try {
    packages = await listIngestedPackages(graphDb);
  } catch {
    return { kind: "latest" };
  }

  const info = packages.find((p) => p.pkg === pkg);
  // `latest` is already the newest final release, or the newest version
  // when there is none.
  const latestStable = info?.latest ?? null;
  // An unlisted version is absent from `packages` (and may be the package's
  // only one), so check it first.
  if (await isVersionUnlisted(graphDb, pkg, ver)) {
    return { kind: "unlisted", latestVersion: latestStable };
  }
  if (!info) return { kind: "latest" };

  const kind = classifyVersionString(ver);

  if (kind === "dev") return { kind: "dev", latestVersion: latestStable };
  if (kind === "pre") return { kind: "pre", latestVersion: latestStable };

  // Final release: is it the latest? (`latest` is a final release whenever
  // the package has one, and this version is one.)
  if (info.latest === ver) return { kind: "latest" };
  return { kind: "old", latestVersion: info.latest };
}

/** The page the viewer is currently rendering, identified by IR address. */
export interface ActivePage {
  qualname?: string;
  docPath?: string;
  examplePath?: string;
}

/**
 * URL of the *same* page in `latestVersion`, so the version banner can send
 * the reader to the equivalent object/doc/example rather than the bundle
 * landing page. Returns null when there is no equivalent — no active page
 * (bundle index, search, …), or the object/doc/example was removed in the
 * newer version — and callers should fall back to the bundle root.
 */
export async function equivalentLatestHref(
  blobStore: BlobStore,
  pkg: string,
  latestVersion: string,
  page: ActivePage
): Promise<string | null> {
  if (page.qualname) {
    const q = page.qualname;
    // Mirror loadModule: the blob may be written with or without a .cbor suffix.
    const found =
      (await blobStore.has({ module: pkg, version: latestVersion, kind: "module", path: q })) ||
      (await blobStore.has({
        module: pkg,
        version: latestVersion,
        kind: "module",
        path: `${q}.cbor`,
      }));
    return found ? linkForQualname(pkg, latestVersion, q) : null;
  }
  if (page.docPath) {
    const found = await blobStore.has({
      module: pkg,
      version: latestVersion,
      kind: "docs",
      path: page.docPath,
    });
    return found ? linkForDoc(pkg, latestVersion, page.docPath) : null;
  }
  if (page.examplePath) {
    const found = await blobStore.has({
      module: pkg,
      version: latestVersion,
      kind: "examples",
      path: page.examplePath,
    });
    return found ? linkForExample(pkg, latestVersion, page.examplePath) : null;
  }
  return null;
}
