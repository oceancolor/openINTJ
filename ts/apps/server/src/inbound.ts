import type { AuthContext } from "@openintj/shared";
import {
  API_TOKEN_ENV,
  INBOUND_TOKEN_ENV,
  resolveApiOrInboundToken,
  resolveAuthContextFromBearer,
} from "@openintj/shared";
import type { Context, Next } from "hono";

/**
 * P2-1 / P2-2 / P3-3 daemon auth helpers.
 * - Inbound read-only surface: OPENINTJ_INBOUND_TOKEN
 * - Full /api command plane: OPENINTJ_API_TOKEN (falls back to inbound token)
 * - AuthContext (principalId) attached when bearer matches (RFC-023)
 * Non-loopback binds require at least one token.
 */

export { API_TOKEN_ENV, INBOUND_TOKEN_ENV };

export const resolveInboundToken = (env: NodeJS.ProcessEnv = process.env): string | undefined => {
  const raw = env[INBOUND_TOKEN_ENV]?.trim();
  return raw && raw.length > 0 ? raw : undefined;
};

/** API token, or inbound token when API-specific token is unset (one secret for both). */
export const resolveApiToken = (env: NodeJS.ProcessEnv = process.env): string | undefined =>
  resolveApiOrInboundToken(env)?.token;

declare module "hono" {
  interface ContextVariableMap {
    auth?: AuthContext;
  }
}

/** True for loopback hosts that keep the daemon local-only by default. */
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
  if (resolveApiToken(env)) return undefined;
  return (
    `P2-2: HOST=${host} is not loopback; set ${API_TOKEN_ENV} or ${INBOUND_TOKEN_ENV} before exposing the daemon, ` +
    `or bind HOST=127.0.0.1. Refusing to start without auth.`
  );
};

const extractPresentedToken = (c: Context): string | undefined => {
  const auth = c.req.header("authorization")?.trim();
  if (auth) {
    const m = /^Bearer\s+(.+)$/i.exec(auth);
    if (m?.[1]?.trim()) return m[1].trim();
  }
  const inboundHeader = c.req.header("x-openintj-inbound-token")?.trim();
  if (inboundHeader && inboundHeader.length > 0) return inboundHeader;
  const apiHeader = c.req.header("x-openintj-api-token")?.trim();
  return apiHeader && apiHeader.length > 0 ? apiHeader : undefined;
};

/**
 * When OPENINTJ_INBOUND_TOKEN is set, require Bearer / X-OpenINTJ-Inbound-Token
 * on all inbound routes except GET /healthz (liveness only).
 */
export const inboundAuthMiddleware = async (
  c: Context,
  next: Next,
): Promise<Response | undefined> => {
  const expected = resolveInboundToken();
  if (!expected) {
    await next();
    return;
  }
  const path = c.req.path;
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
  return;
};

/**
 * P2-2 / P3-3: when OPENINTJ_API_TOKEN (or inbound fallback) is set, require it on /api/*.
 * On success, attach AuthContext (principalId) for downstream handlers.
 * Root /healthz stays open for liveness.
 */
export const apiAuthMiddleware = async (c: Context, next: Next): Promise<Response | undefined> => {
  const expected = resolveApiToken();
  if (!expected) {
    await next();
    return;
  }
  const presented = extractPresentedToken(c);
  const auth = resolveAuthContextFromBearer(presented);
  if (!auth) {
    return c.json(
      {
        error: "api_unauthorized",
        hint: `Provide Authorization: Bearer <${API_TOKEN_ENV}|${INBOUND_TOKEN_ENV}> or X-OpenINTJ-Api-Token`,
      },
      401,
    );
  }
  c.set("auth", auth);
  await next();
  return;
};
