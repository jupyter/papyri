// In-process throttling for password login (`POST /api/auth/login`).
//
// Two independent guards, both in memory — the viewer is a single long-running
// Node process, so there is no shared store to coordinate with, and a restart
// resetting the counters is acceptable:
//
// 1. A global cap on concurrent password verifications. Argon2id is
//    deliberately expensive, so a flood of login POSTs is a CPU-exhaustion
//    vector against the whole server. Requests over the cap are refused with
//    429 before any hashing happens.
// 2. A per-username failure budget. After `maxFailures` wrong passwords inside
//    `windowMs`, further attempts for that username are refused (again before
//    hashing) until the window expires. Applies to every submitted username,
//    existing or not, so the 429 does not reveal account existence.
//
// No per-IP limit: behind the reverse proxy the socket address is the proxy's,
// and `X-Forwarded-For` is client-controlled unless the proxy is known to
// overwrite it. The trade-off of (2) is that anyone can lock a known username
// out of *password* login for one window; passkey login is unaffected.

export interface LoginLimiterOptions {
  /** Max password verifications running at once, server-wide. */
  maxConcurrent?: number;
  /** Failed attempts per username before it is locked. */
  maxFailures?: number;
  /** Failure-counting window and lockout duration, in milliseconds. */
  windowMs?: number;
  /** Upper bound on tracked usernames (oldest evicted first). */
  maxTracked?: number;
  /** Clock, injectable for tests. */
  now?: () => number;
}

interface FailureEntry {
  count: number;
  /** When the current window started (first failure). */
  since: number;
}

export type LoginGate =
  { ok: true; release: () => void } | { ok: false; retryAfterSeconds: number };

export class LoginLimiter {
  readonly maxConcurrent: number;
  readonly maxFailures: number;
  readonly windowMs: number;
  readonly maxTracked: number;
  private readonly now: () => number;
  private inFlight = 0;
  private readonly failures = new Map<string, FailureEntry>();

  constructor(opts: LoginLimiterOptions = {}) {
    this.maxConcurrent = opts.maxConcurrent ?? 4;
    this.maxFailures = opts.maxFailures ?? 10;
    this.windowMs = opts.windowMs ?? 15 * 60 * 1000;
    this.maxTracked = opts.maxTracked ?? 10_000;
    this.now = opts.now ?? Date.now;
  }

  /**
   * Ask to run one password verification for `username`. On `ok`, the caller
   * MUST call `release()` once verification finishes (use try/finally).
   */
  acquire(username: string): LoginGate {
    const entry = this.liveEntry(username);
    if (entry && entry.count >= this.maxFailures) {
      return { ok: false, retryAfterSeconds: this.secondsLeft(entry) };
    }
    if (this.inFlight >= this.maxConcurrent) {
      return { ok: false, retryAfterSeconds: 1 };
    }
    this.inFlight++;
    let released = false;
    return {
      ok: true,
      release: () => {
        if (released) return;
        released = true;
        this.inFlight--;
      },
    };
  }

  /** Record a wrong password for `username`. */
  recordFailure(username: string): void {
    const entry = this.liveEntry(username);
    if (entry) {
      entry.count++;
      return;
    }
    if (this.failures.size >= this.maxTracked) {
      // Map iterates in insertion order: drop the oldest entry.
      const oldest = this.failures.keys().next().value;
      if (oldest !== undefined) this.failures.delete(oldest);
    }
    this.failures.set(username, { count: 1, since: this.now() });
  }

  /** Forget failures for `username` after a successful login. */
  recordSuccess(username: string): void {
    this.failures.delete(username);
  }

  /** Current entry for `username`, dropping it if its window has expired. */
  private liveEntry(username: string): FailureEntry | undefined {
    const entry = this.failures.get(username);
    if (entry && this.now() - entry.since >= this.windowMs) {
      this.failures.delete(username);
      return undefined;
    }
    return entry;
  }

  private secondsLeft(entry: FailureEntry): number {
    return Math.max(1, Math.ceil((entry.since + this.windowMs - this.now()) / 1000));
  }
}

let shared: LoginLimiter | undefined;

/** Process-wide limiter used by the login endpoint. */
export function getLoginLimiter(): LoginLimiter {
  shared ??= new LoginLimiter();
  return shared;
}
