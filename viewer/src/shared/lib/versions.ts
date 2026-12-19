// PEP 440 version parsing and ordering, shared by the docs and admin hosts.
//
// Ordering follows PEP 440 (and `packaging.version`): epoch, release with
// trailing zeros ignored, then dev < pre (a < b < rc) < final < post, and a
// local label (`+git…`) sorts after the same public version. A string that is
// not a PEP 440 version sorts below every valid one.

const PEP440_RE = new RegExp(
  "^v?" +
    "(?:(\\d+)!)?" + // epoch
    "(\\d+(?:\\.\\d+)*)" + // release
    "(?:[-_.]?(a|alpha|b|beta|c|rc|pre|preview)[-_.]?(\\d+)?)?" + // pre
    "(?:-(\\d+)|[-_.]?(post|rev|r)[-_.]?(\\d+)?)?" + // post
    "(?:[-_.]?(dev)[-_.]?(\\d+)?)?" + // dev
    "(?:\\+([a-z0-9]+(?:[-_.][a-z0-9]+)*))?$", // local
  "i"
);

export interface ParsedVersion {
  epoch: number;
  release: number[];
  pre: { kind: "a" | "b" | "rc"; n: number } | null;
  post: number | null;
  dev: number | null;
  local: (number | string)[] | null;
}

function preKind(s: string): "a" | "b" | "rc" {
  const l = s.toLowerCase();
  if (l === "a" || l === "alpha") return "a";
  if (l === "b" || l === "beta") return "b";
  return "rc";
}

/** Parse a PEP 440 version, or return null when `ver` is not one. */
export function parseVersion(ver: string): ParsedVersion | null {
  const m = PEP440_RE.exec(ver.trim());
  if (!m) return null;
  const [, epoch, release, preL, preN, postImplicit, postL, postN, devL, devN, local] = m;
  return {
    epoch: epoch ? Number(epoch) : 0,
    release: release!.split(".").map(Number),
    pre: preL ? { kind: preKind(preL), n: Number(preN ?? 0) } : null,
    post: postImplicit != null ? Number(postImplicit) : postL ? Number(postN ?? 0) : null,
    dev: devL ? Number(devN ?? 0) : null,
    local: local
      ? local
          .toLowerCase()
          .split(/[-_.]/)
          .map((s) => (/^\d+$/.test(s) ? Number(s) : s))
      : null,
  };
}

/** Whether `ver` is a final release: a valid version with no pre or dev part. */
export function isFinalRelease(ver: string): boolean {
  const p = parseVersion(ver);
  return p !== null && p.pre === null && p.dev === null;
}

/**
 * `dev` for development builds (`.devN`, including `1.0rc1.dev0`), `pre` for
 * alpha/beta/rc, `release` for final releases. A string that is not a PEP
 * 440 version counts as `dev`: nothing says it is a release.
 */
export function classifyVersionString(ver: string): "dev" | "pre" | "release" {
  const p = parseVersion(ver);
  if (!p || p.dev !== null) return "dev";
  if (p.pre !== null) return "pre";
  return "release";
}

const PRE_RANK = { a: 0, b: 1, rc: 2 } as const;

function cmpNum(a: number, b: number): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function cmpRelease(a: number[], b: number[]): number {
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const c = cmpNum(a[i] ?? 0, b[i] ?? 0);
    if (c !== 0) return c;
  }
  return 0;
}

// Pre-release key: a bare dev release (`1.0.dev0`) sorts before every
// pre-release of 1.0, and a version with no pre part after all of them.
function preKey(p: ParsedVersion): [number, number] {
  if (p.pre) return [PRE_RANK[p.pre.kind], p.pre.n];
  if (p.post === null && p.dev !== null) return [-1, 0];
  return [3, 0];
}

function cmpLocal(a: (number | string)[] | null, b: (number | string)[] | null): number {
  if (a === null || b === null) return a === b ? 0 : a === null ? -1 : 1;
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const x = a[i];
    const y = b[i];
    if (x === undefined || y === undefined) return x === undefined ? -1 : 1;
    if (typeof x === "number" && typeof y === "number") {
      const c = cmpNum(x, y);
      if (c !== 0) return c;
    } else if (typeof x === "number" || typeof y === "number") {
      // A numeric segment outranks an alphanumeric one.
      return typeof x === "number" ? 1 : -1;
    } else if (x !== y) {
      return x < y ? -1 : 1;
    }
  }
  return 0;
}

/** PEP 440 comparison: negative when `a` is older than `b`. */
export function compareParsed(a: ParsedVersion, b: ParsedVersion): number {
  return (
    cmpNum(a.epoch, b.epoch) ||
    cmpRelease(a.release, b.release) ||
    cmpNum(preKey(a)[0], preKey(b)[0]) ||
    cmpNum(preKey(a)[1], preKey(b)[1]) ||
    cmpNum(a.post ?? -1, b.post ?? -1) ||
    cmpNum(a.dev ?? Infinity, b.dev ?? Infinity) ||
    cmpLocal(a.local, b.local)
  );
}

/**
 * Sort comparator: the newest version first. Strings that are not PEP 440
 * versions go last, in reverse lexical order among themselves.
 */
export function compareVersionsDesc(a: string, b: string): number {
  const pa = parseVersion(a);
  const pb = parseVersion(b);
  if (pa && pb) return compareParsed(pb, pa) || (a < b ? 1 : a > b ? -1 : 0);
  if (pa || pb) return pa ? -1 : 1;
  return a < b ? 1 : a > b ? -1 : 0;
}

/**
 * The version `latest` stands for: the newest final release, or the newest
 * version overall when there is no final release. `versions` must be sorted
 * newest first.
 */
export function pickLatest(versions: readonly string[]): string | undefined {
  return versions.find(isFinalRelease) ?? versions[0];
}
