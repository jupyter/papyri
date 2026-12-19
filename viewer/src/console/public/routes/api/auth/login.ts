import type { APIRoute } from "astro";
import { getAuthDb, SESSION_COOKIE, SESSION_TTL_SECONDS } from "../../../../lib/auth-db.ts";
import { respond } from "../../../../../shared/lib/api-utils.ts";
import { getLoginLimiter } from "../../../../lib/login-limiter.ts";

export const prerender = false;

export const POST: APIRoute = async ({ request, cookies }) => {
  let data: { username?: unknown; password?: unknown };
  try {
    data = await request.json();
  } catch {
    return respond({ success: false, message: "Invalid request body" }, 400);
  }

  const { username, password } = data;
  if (typeof username !== "string" || typeof password !== "string") {
    return respond({ success: false, message: "Username and password are required" }, 400);
  }

  // Throttle before any Argon2 work: a per-username failure budget plus a
  // server-wide cap on concurrent verifications (see console/lib/login-limiter.ts).
  const limiter = getLoginLimiter();
  const gate = limiter.acquire(username);
  if (!gate.ok) {
    return respond({ success: false, message: "Too many login attempts. Try again later." }, 429, {
      "Retry-After": String(gate.retryAfterSeconds),
    });
  }

  const auth = await getAuthDb();
  let user;
  try {
    user = await auth.verifyLogin(username, password);
  } finally {
    gate.release();
  }
  if (!user) {
    // Fail closed: unknown user, wrong password, or no users configured at all
    // all return the same generic 401 (verifyLogin is constant-time).
    limiter.recordFailure(username);
    return respond({ success: false, message: "Invalid credentials" }, 401);
  }
  limiter.recordSuccess(username);

  const { token } = auth.createSession(user.id);
  cookies.set(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: "strict",
    maxAge: SESSION_TTL_SECONDS,
    path: "/",
  });

  return respond({ success: true, message: "Login successful" });
};
