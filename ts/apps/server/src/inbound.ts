import type { Context, Next } from "hono";

/**
 * P2-1 inbound surface helpers: read-only whitelist + optional bearer token.
 * Non-loopback binds require a token so the command plane stays off the public net.
 */

export const INBOUND_TOKEN_ENV = "OPENINTJ_INBOUND_TOKEN";

export const resolveInboundToken = (
  env: NodeJS.ProcessEnv = process.env,
): string | undefined => {
  const raw = env[INBOUND_TOKEN_ENV]?.trim();
  return raw && raw.length > 0 ? raw : undefined;
};

/** True for loopback hosts that keep the inbound surface local-only by default. */
export const isLoopbackHost = (host: string): boolean => {
  const h = host.trim().toLowerCase();
  return (
    h === "127.0.0.1" ||
    h === "localhost" ||
    h === "::1" ||
    h === "[::1]" ||
    h === "0:0:0:0:0:0:0:1"
  );
};

/**
 * Fail-closed when binding beyond loopback without a token.
 * Returns a human-readable error, or undefined when safe to start.
 */
export const assertInboundBindSafe = (
  host: string,
  env: NodeJS.ProcessEnv = process.env,
): string | undefined => {
  if (isLoopbackHost(host)) return undefined;
  if (resolveInboundToken(env)) return undefined;
  return (
    `P2-1: HOST=${host} is not loopback; set ${INBOUND_TOKEN_ENV} before exposing the daemon, ` +
    `or bind HOST=127.0.0.1. Refusing to start without inbound auth.`
  );
};

const extractPresentedToken = (c: Context): string | undefined => {
  const auth = c.req.header("authorization")?.trim();
  if (auth) {
    const m = /^Bearer\s+(.+)$/i.exec(auth);
    if (m?.[1]?.trim()) return m[1].trim();
  }
  const header = c.req.header("x-openintj-inbound-token")?.trim();
  return header && header.length > 0 ? header : undefined;
};

/**
 * When OPENINTJ_INBOUND_TOKEN is set, require Bearer / X-OpenINTJ-Inbound-Token
 * on all inbound routes except GET /healthz (liveness only).
 */
export const inboundAuthMiddleware = async (c: Context, next: Next): Promise<Response | void> => {
  const expected = resolveInboundToken();
  if (!expected) {
    await next();
    return;
  }
  const path = c.req.path;
  // Mounted under /inbound/v1 → path may be relative to mount ("/healthz") or absolute.
  if (path === "/healthz" || path.endsWith("/inbound/v1/healthz")) {
    await next();
    return;
  }
  const presented = extractPresentedToken(c);
  if (!presented || presented !== expected) {
    return c.json(
      {
        error: "inbound_unauthorized",
        hint: `Provide Authorization: Bearer <${INBOUND_TOKEN_ENV}> or X-OpenINTJ-Inbound-Token`,
      },
      401,
    );
  }
  await next();
};
