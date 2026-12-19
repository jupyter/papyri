// SSRF guard for server-side fetches of admin-supplied URLs (intersphinx
// `objects.inv`, see console/admin/routes/api/inventory.ts).
//
// `isSafeUrl` rejects URLs whose host is a loopback, private, link-local or
// otherwise internal IP literal (or `localhost`). `safeFetch` applies it to
// the initial URL AND to every redirect hop: fetch's default
// `redirect: "follow"` would let a public host 302 the server to
// `http://169.254.169.254/…`, so redirects are followed manually here.
//
// Hostnames are not resolved: a public name whose A record points at an
// internal address (DNS rebinding) is out of scope for this guard.

import { isIPv4, isIPv6 } from "node:net";

/** Redirect hops `safeFetch` follows before giving up. */
export const MAX_REDIRECTS = 5;

/** Thrown by `safeFetch` when a URL or redirect target fails `isSafeUrl`. */
export class UnsafeUrlError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UnsafeUrlError";
  }
}

function isBlockedIPv4(ip: string): boolean {
  const [a, b] = ip.split(".").map((p) => parseInt(p, 10));
  return (
    a === 0 || // 0.0.0.0/8 ("this network"; 0.0.0.0 reaches localhost)
    a === 10 || // 10.0.0.0/8 private
    a === 127 || // 127.0.0.0/8 loopback
    (a === 100 && b >= 64 && b <= 127) || // 100.64.0.0/10 carrier-grade NAT
    (a === 169 && b === 254) || // 169.254.0.0/16 link-local, cloud metadata
    (a === 172 && b >= 16 && b <= 31) || // 172.16.0.0/12 private
    (a === 192 && b === 168) // 192.168.0.0/16 private
  );
}

/**
 * Expand an IPv6 literal to its eight 16-bit groups. Only called on strings
 * that `isIPv6` accepted; a trailing dotted IPv4 part is folded into two groups.
 */
function ipv6Groups(ip: string): number[] {
  let s = ip.toLowerCase();
  const v4 = s.match(/(\d+\.\d+\.\d+\.\d+)$/);
  if (v4) {
    const [a, b, c, d] = v4[1].split(".").map((p) => parseInt(p, 10));
    s = s.slice(0, -v4[1].length) + `${((a << 8) | b).toString(16)}:${((c << 8) | d).toString(16)}`;
  }
  const [head, tail] = s.includes("::") ? s.split("::") : [s, undefined];
  const h = head ? head.split(":") : [];
  const t = tail ? tail.split(":") : [];
  const fill = tail === undefined ? [] : Array(8 - h.length - t.length).fill("0");
  return [...h, ...fill, ...t].map((g) => parseInt(g, 16));
}

function isBlockedIPv6(ip: string): boolean {
  const g = ipv6Groups(ip);
  if (g.slice(0, 7).every((x) => x === 0) && (g[7] === 0 || g[7] === 1)) {
    return true; // :: unspecified, ::1 loopback
  }
  // IPv4-mapped (::ffff:a.b.c.d) — the URL parser rewrites
  // [::ffff:169.254.169.254] to [::ffff:a9fe:a9fe], so check the embedded v4.
  if (g.slice(0, 5).every((x) => x === 0) && g[5] === 0xffff) {
    return isBlockedIPv4(`${g[6] >> 8}.${g[6] & 0xff}.${g[7] >> 8}.${g[7] & 0xff}`);
  }
  if ((g[0] & 0xfe00) === 0xfc00) return true; // fc00::/7 unique local
  if ((g[0] & 0xffc0) === 0xfe80) return true; // fe80::/10 link-local
  return false;
}

/**
 * True when `rawUrl` is an http(s) URL whose host is not localhost or an
 * internal IP literal. Non-literal hostnames are allowed (see module note).
 */
export function isSafeUrl(rawUrl: string): boolean {
  let u: URL;
  try {
    u = new URL(rawUrl);
  } catch {
    return false;
  }
  if (u.protocol !== "http:" && u.protocol !== "https:") return false;

  // The URL parser already canonicalises IPv4 forms (0x7f.1, 2130706433, …)
  // to dotted quads, and wraps IPv6 in brackets.
  const host = u.hostname.toLowerCase().replace(/^\[(.*)\]$/, "$1");
  if (!host) return false;
  const bare = host.replace(/\.$/, "");
  if (bare === "localhost" || bare.endsWith(".localhost")) return false;
  if (isIPv4(host)) return !isBlockedIPv4(host);
  if (isIPv6(host)) return !isBlockedIPv6(host);
  return true;
}

/**
 * `fetch` that re-validates every hop with `isSafeUrl`, following at most
 * `MAX_REDIRECTS` redirects. Throws `UnsafeUrlError` when the initial URL or
 * any redirect target is unsafe, or when the redirect chain is too long.
 * `fetchImpl` is injectable for tests.
 */
export async function safeFetch(
  url: string,
  init: RequestInit = {},
  fetchImpl: typeof fetch = fetch
): Promise<Response> {
  let current = url;
  for (let hop = 0; ; hop++) {
    if (!isSafeUrl(current)) {
      throw new UnsafeUrlError(
        hop === 0
          ? "URL targets a private or reserved address"
          : `redirect to a private or reserved address (${current})`
      );
    }
    const res = await fetchImpl(current, { ...init, redirect: "manual" });
    const location = res.headers.get("location");
    if (res.status < 300 || res.status >= 400 || res.status === 304 || !location) {
      return res;
    }
    await res.body?.cancel();
    if (hop >= MAX_REDIRECTS) {
      throw new UnsafeUrlError(`too many redirects (> ${MAX_REDIRECTS})`);
    }
    current = new URL(location, current).toString();
  }
}
