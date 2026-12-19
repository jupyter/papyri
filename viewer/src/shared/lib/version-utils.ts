import {
  compareVersionsDesc,
  isVersionUnlisted,
  listIngestedPackages,
  type IngestedPackage,
} from "./ir-reader.ts";
import { linkForDoc, linkForExample, linkForQualname } from "./links.ts";
import type { BlobStore, GraphDb } from "papyri-ingest";

export type VersionStatus =
  | { kind: "latest" }
  | { kind: "old"; latestVersion: string }
  | { kind: "dev"; latestVersion: string | null }
  | { kind: "pre"; latestVersion: string | null }
  | { kind: "unlisted"; latestVersion: string | null };

const DEV_RE = /\.dev\d*$/i;
const PRE_RE = /(a|alpha|b|beta|rc)\d*$/i;

export function classifyVersionString(ver: string): "dev" | "pre" | "release" {
  if (DEV_RE.test(ver)) return "dev";
  if (PRE_RE.test(ver)) return "pre";
  return "release";
}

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
  // Latest stable: first version that is a plain release, or fall back to the
  // first version overall if there are no stable releases.
  const latestStable = info
    ? (info.versions.find((v) => classifyVersionString(v) === "release") ?? info.latest)
    : null;
  // An unlisted version is absent from `packages` (and may be the package's
  // only one), so check it first.
  if (await isVersionUnlisted(graphDb, pkg, ver)) {
    return { kind: "unlisted", latestVersion: latestStable };
  }
  if (!info) return { kind: "latest" };

  const kind = classifyVersionString(ver);

  if (kind === "dev") return { kind: "dev", latestVersion: latestStable ?? null };
  if (kind === "pre") return { kind: "pre", latestVersion: latestStable ?? null };

  // Stable release — is it the latest?
  const stableVersions = info.versions.filter((v) => classifyVersionString(v) === "release");
  if (stableVersions.length === 0) return { kind: "latest" };
  stableVersions.sort(compareVersionsDesc);
  if (stableVersions[0] === ver) return { kind: "latest" };
  return { kind: "old", latestVersion: stableVersions[0]! };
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
