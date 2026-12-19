// Project summaries for the maintainer pages (`/home`, `/projects`,
// `/projects/<pkg>`): which projects the signed-in user may publish, and for
// each one the versions on the server, newest first, with their status.
//
// Metadata only. The admin host never renders bundle content (user-uploaded
// HTML next to the session cookie), so this reads names, versions, sizes,
// timestamps and visibility flags from the graph DB and raw archive, and
// links every version out to the docs host.

import type { ProjectVersion } from "../components/ProjectVersionsPanel.tsx";
import type { AuthDb, Project, PublicUser, UploadActor, UploadEvent } from "./auth-db.ts";
import { getBackends } from "../../shared/lib/backends.ts";
import { compareVersionsDesc, isFinalRelease } from "../../shared/lib/versions.ts";
import { linkForBundle } from "../../shared/lib/links.ts";
import { docsHref } from "../../shared/lib/role.ts";

export interface ProjectSummary {
  name: string;
  id: number;
  /** Newest first. */
  versions: ProjectVersion[];
  /** The version the docs host serves as "latest", if any is listed. */
  latest: ProjectVersion | null;
  unlistedCount: number;
  /** Most recent upload attempt (successful or not), if any was recorded. */
  lastUpload: UploadEvent | null;
  /** `owner/repo` of each registered trusted publisher. */
  publisherRepos: string[];
}

/** Projects `user` may publish: every project for an admin, else their memberships. */
export function projectsFor(auth: AuthDb, user: PublicUser): Project[] {
  if (user.is_admin) return auth.listProjects();
  return auth
    .listUserProjects(user.id)
    .map((name) => auth.getProjectByName(name))
    .filter((p) => p !== null);
}

/** Admin-host URL of a project's page. */
export function projectHref(pkg: string): string {
  return `/projects/${encodeURIComponent(pkg)}`;
}

/** Admin-host URL of a version's ingest report. */
export function reportHref(pkg: string, ver: string): string {
  return `/projects/${encodeURIComponent(pkg)}/${encodeURIComponent(ver)}`;
}

/**
 * Summaries of `projects`, in the given order. One pass over the bundle table
 * and the raw archive, however many projects there are.
 */
export async function loadProjectSummaries(
  auth: AuthDb,
  projects: readonly Project[]
): Promise<ProjectSummary[]> {
  const { rawStore, graphDb } = await getBackends();
  const ingested = await graphDb.all<{
    module: string;
    version: string;
    bundle_size_bytes: number;
    ingested_at: number;
    visibility: string | null;
  }>(
    "SELECT b.module, b.version, b.bundle_size_bytes, b.ingested_at, s.visibility FROM bundles b" +
      " LEFT JOIN version_settings s ON s.module = b.module AND s.version = b.version"
  );
  const archived = await rawStore.list();

  const names = new Set(projects.map((p) => p.name));
  const byProject = new Map<string, Map<string, ProjectVersion>>();
  function slot(pkg: string, ver: string): ProjectVersion {
    let m = byProject.get(pkg);
    if (!m) byProject.set(pkg, (m = new Map()));
    let v = m.get(ver);
    if (!v) {
      v = {
        ver,
        ingested: false,
        archived: false,
        sizeBytes: null,
        ingestedAt: null,
        unlisted: false,
        latest: false,
        href: docsHref(linkForBundle(pkg, ver)),
        reportHref: reportHref(pkg, ver),
      };
      m.set(ver, v);
    }
    return v;
  }
  for (const r of ingested) {
    if (!names.has(r.module)) continue;
    const v = slot(r.module, r.version);
    v.ingested = true;
    v.sizeBytes = r.bundle_size_bytes;
    v.ingestedAt = r.ingested_at;
    v.unlisted = r.visibility === "unlisted";
  }
  for (const r of archived) {
    if (names.has(r.pkg)) slot(r.pkg, r.ver).archived = true;
  }

  const publishers = auth.listOidcPublishers();
  return projects.map((p) => {
    const versions = [...(byProject.get(p.name)?.values() ?? [])].sort((a, b) =>
      compareVersionsDesc(a.ver, b.ver)
    );
    // Same rule as the docs' version banner: the newest plain release among
    // the listed (ingested, not unlisted) versions, else the newest listed one.
    const live = versions.filter((v) => v.ingested && !v.unlisted);
    const latest = live.find((v) => isFinalRelease(v.ver)) ?? live[0] ?? null;
    if (latest) latest.latest = true;
    return {
      name: p.name,
      id: p.id,
      versions,
      latest,
      unlistedCount: versions.filter((v) => v.unlisted).length,
      lastUpload: auth.listUploadEvents(p.name, 1)[0] ?? null,
      publisherRepos: publishers
        .filter((pub) => pub.project_id === p.id)
        .map((pub) => pub.repository),
    };
  });
}

/** Most recently active first (last upload, else newest ingest), then by name. */
export function byRecentActivity(a: ProjectSummary, b: ProjectSummary): number {
  const t = (s: ProjectSummary) =>
    Math.max(s.lastUpload?.at ?? 0, ...s.versions.map((v) => v.ingestedAt ?? 0));
  return t(b) - t(a) || a.name.localeCompare(b.name);
}

/** Short text for who uploaded, plus a link to the GitHub run when known. */
export function describeActor(a: UploadActor): { text: string; href: string | null } {
  switch (a.kind) {
    case "global":
      return { text: "deployment upload token", href: null };
    case "open":
      return { text: "open local upload", href: null };
    case "user":
      return {
        text: a.tokenName ? `${a.username} (token "${a.tokenName}")` : a.username,
        href: null,
      };
    case "oidc": {
      const ref = a.gitRef?.replace(/^refs\/(heads|tags)\//, "") ?? null;
      const sha = a.sha ? a.sha.slice(0, 7) : null;
      const where = [ref, sha].filter(Boolean).join(" @ ");
      return {
        text: `GitHub Actions ${a.repository}${where ? ` (${where})` : ""}`,
        // The repository was validated when the publisher was registered and
        // matched the verified token; the run id must be numeric to link.
        href:
          a.runId && /^\d+$/.test(a.runId)
            ? `https://github.com/${a.repository}/actions/runs/${a.runId}`
            : null,
      };
    }
  }
}

/** `2026-12-19 14:03 UTC` from Unix epoch seconds. */
export function formatUtc(epoch: number): string {
  return new Date(epoch * 1000).toISOString().slice(0, 16).replace("T", " ") + " UTC";
}

const RELATIVE = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
const UNITS: Array<[Intl.RelativeTimeFormatUnit, number]> = [
  ["year", 365 * 86400],
  ["month", 30 * 86400],
  ["week", 7 * 86400],
  ["day", 86400],
  ["hour", 3600],
  ["minute", 60],
];

/** `3 days ago` from Unix epoch seconds, relative to `now` (epoch seconds). */
export function formatAgo(epoch: number, now: number = Date.now() / 1000): string {
  const delta = epoch - now;
  for (const [unit, secs] of UNITS) {
    if (Math.abs(delta) >= secs) return RELATIVE.format(Math.round(delta / secs), unit);
  }
  return "just now";
}
