import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";

/**
 * Where the auth DB lives, and whether that place is likely to survive a
 * container rebuild.
 *
 * The auth DB holds accounts, sessions, passkeys and minted upload tokens. On
 * a hosted deployment it must sit on a persistent volume; if it lands in the
 * container's writable layer (e.g. the `~/.papyri/auth.db` default), every
 * rebuild silently wipes it. A plain "PAPYRI_AUTH_DB is unset" check is not
 * enough: the Dockerfile always sets it, yet the volume may not be mounted.
 * So inside a container we check whether the DB's directory is on a mount
 * other than the root filesystem.
 */
export interface AuthDbLocation {
  path: string;
  /** True when PAPYRI_AUTH_DB was not set and the home-dir default is used. */
  isDefault: boolean;
  /** Human-readable reason the location is likely non-persistent, or null. */
  warning: string | null;
}

export interface LocationProbe {
  env: Record<string, string | undefined>;
  home: string;
  /** Whether the process runs inside a container (Docker, Podman, k8s). */
  inContainer: boolean;
  /** Mount points visible to the process; null when unknown. */
  mountPoints: string[] | null;
}

/** Longest mount point that contains `p` ("/" when none deeper matches). */
export function mountPointFor(p: string, mountPoints: string[]): string {
  let best = "/";
  for (const m of mountPoints) {
    if (m === "/") continue;
    if ((p === m || p.startsWith(m.endsWith("/") ? m : m + "/")) && m.length > best.length) {
      best = m;
    }
  }
  return best;
}

/** Pure decision logic, kept separate from filesystem probing for tests. */
export function resolveAuthDbLocation(probe: LocationProbe): AuthDbLocation {
  const configured = probe.env.PAPYRI_AUTH_DB;
  const isDefault = !configured;
  const path = resolve(configured || join(probe.home, ".papyri", "auth.db"));
  let warning: string | null = null;
  if (probe.inContainer) {
    if (probe.mountPoints !== null) {
      if (mountPointFor(dirname(path), probe.mountPoints) === "/") {
        warning =
          `The auth DB (${path}) is not on a mounted volume, so accounts, ` +
          `sessions, passkeys and upload tokens will be lost when the ` +
          `container is rebuilt. Mount a volume there or point ` +
          `PAPYRI_AUTH_DB at one.`;
      }
    } else if (isDefault) {
      warning =
        `PAPYRI_AUTH_DB is not set, so the auth DB is at ${path} inside the ` +
        `container and will be lost when it is rebuilt. Point PAPYRI_AUTH_DB ` +
        `at a mounted volume.`;
    }
  }
  return { path, isDefault, warning };
}

/** Mount points from /proc/self/mountinfo (field 5), or null if unreadable. */
function readMountPoints(): string[] | null {
  try {
    return readFileSync("/proc/self/mountinfo", "utf8")
      .split("\n")
      .filter((l) => l.trim())
      .map((l) => l.split(" ")[4].replace(/\\040/g, " "));
  } catch {
    return null;
  }
}

function detectContainer(): boolean {
  return (
    existsSync("/.dockerenv") ||
    existsSync("/run/.containerenv") ||
    process.env.KUBERNETES_SERVICE_HOST !== undefined
  );
}

let _cached: AuthDbLocation | null = null;

/** The auth DB location for this process, probed once. */
export function authDbLocation(): AuthDbLocation {
  if (!_cached) {
    const inContainer = detectContainer();
    _cached = resolveAuthDbLocation({
      env: process.env,
      home: homedir(),
      inContainer,
      mountPoints: inContainer ? readMountPoints() : null,
    });
  }
  return _cached;
}
