/**
 * P3-3 / RFC-023: principal-aware auth context (shared-secret + future OAuth).
 * Secrets stay in env/keyring; this module only carries identity metadata.
 */

export const API_PRINCIPAL_ENV = "OPENINTJ_API_PRINCIPAL";
export const API_TOKEN_ENV = "OPENINTJ_API_TOKEN";
export const INBOUND_TOKEN_ENV = "OPENINTJ_INBOUND_TOKEN";

export type AuthSource = "local" | "api_token" | "inbound_token" | "oauth";

export interface AuthContext {
  principalId: string;
  source: AuthSource;
  /** Optional OAuth / capability scopes. */
  scopes?: readonly string[];
  expiresAt?: number;
}

export interface CredentialRef {
  /** Env var name holding the secret (never the secret itself). */
  envVar: string;
}

/** Read a secret by env-var reference; empty/missing → undefined (fail-closed callers). */
export const resolveCredential = (
  ref: CredentialRef,
  env: NodeJS.ProcessEnv = process.env,
): string | undefined => {
  const raw = env[ref.envVar]?.trim();
  return raw && raw.length > 0 ? raw : undefined;
};

export const resolveApiOrInboundToken = (
  env: NodeJS.ProcessEnv = process.env,
): { token: string; source: "api_token" | "inbound_token" } | undefined => {
  const api = env[API_TOKEN_ENV]?.trim();
  if (api) return { token: api, source: "api_token" };
  const inbound = env[INBOUND_TOKEN_ENV]?.trim();
  if (inbound) return { token: inbound, source: "inbound_token" };
  return undefined;
};

/**
 * Map a presented bearer to AuthContext.
 * v1: equality with OPENINTJ_API_TOKEN / INBOUND_TOKEN → configured principal.
 * Future: OAuth access-token introspection / JWT.
 */
export const resolveAuthContextFromBearer = (
  presented: string | undefined,
  env: NodeJS.ProcessEnv = process.env,
): AuthContext | undefined => {
  if (!presented?.trim()) return undefined;
  const expected = resolveApiOrInboundToken(env);
  if (!expected || presented.trim() !== expected.token) return undefined;
  const principalId = env[API_PRINCIPAL_ENV]?.trim() || "local-api";
  return {
    principalId,
    source: expected.source,
  };
};

/** Local / CLI sessions without HTTP bearer. */
export const localAuthContext = (principalId = "local-user"): AuthContext => ({
  principalId,
  source: "local",
});

/** Map an OAuth token set (e.g. Tencent Docs) to AuthContext. */
export const authContextFromOAuth = (opts: {
  openId?: string;
  scopes?: readonly string[];
  expiresAt?: number;
  principalId?: string;
}): AuthContext => ({
  principalId: opts.principalId?.trim() || opts.openId?.trim() || "oauth-user",
  source: "oauth",
  ...(opts.scopes ? { scopes: opts.scopes } : {}),
  ...(typeof opts.expiresAt === "number" ? { expiresAt: opts.expiresAt } : {}),
});
