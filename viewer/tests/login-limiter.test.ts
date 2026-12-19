// In-memory password-login throttle (console/lib/login-limiter.ts).
import { describe, it, expect } from "vitest";
import { LoginLimiter } from "../src/console/lib/login-limiter.ts";

function clock(start = 0) {
  const c = { t: start, now: () => c.t };
  return c;
}

describe("LoginLimiter", () => {
  it("caps concurrent verifications server-wide", () => {
    const lim = new LoginLimiter({ maxConcurrent: 2 });
    const a = lim.acquire("a");
    const b = lim.acquire("b");
    expect(a.ok && b.ok).toBe(true);
    const c = lim.acquire("c");
    expect(c).toEqual({ ok: false, retryAfterSeconds: 1 });
    if (a.ok) {
      a.release();
      a.release(); // idempotent: must not free a second slot
    }
    expect(lim.acquire("c").ok).toBe(true);
    expect(lim.acquire("d").ok).toBe(false);
  });

  it("locks a username after maxFailures until the window expires", () => {
    const c = clock();
    const lim = new LoginLimiter({ maxFailures: 3, windowMs: 60_000, now: c.now });
    for (let i = 0; i < 3; i++) lim.recordFailure("admin");
    c.t = 15_000;
    const gate = lim.acquire("admin");
    expect(gate).toEqual({ ok: false, retryAfterSeconds: 45 });
    // Other usernames are unaffected.
    expect(lim.acquire("other").ok).toBe(true);
    c.t = 60_000;
    expect(lim.acquire("admin").ok).toBe(true);
  });

  it("locks unknown usernames the same way (no account enumeration)", () => {
    const lim = new LoginLimiter({ maxFailures: 1 });
    lim.recordFailure("no-such-user");
    expect(lim.acquire("no-such-user").ok).toBe(false);
  });

  it("clears failures on success", () => {
    const lim = new LoginLimiter({ maxFailures: 2 });
    lim.recordFailure("u");
    lim.recordSuccess("u");
    lim.recordFailure("u");
    expect(lim.acquire("u").ok).toBe(true);
  });

  it("bounds the number of tracked usernames", () => {
    const lim = new LoginLimiter({ maxFailures: 1, maxTracked: 2 });
    lim.recordFailure("a");
    lim.recordFailure("b");
    lim.recordFailure("c"); // evicts "a"
    expect(lim.acquire("a").ok).toBe(true);
    expect(lim.acquire("b").ok).toBe(false);
    expect(lim.acquire("c").ok).toBe(false);
  });
});
