/**
 * P3-5 / RFC-024: Tencent Docs OAuth 2.0 authorization-code provider.
 * Client secret stays in env; tokens persist via credential ring path (not MCP JSON).
 */
import { type AuthContext, type StoredOAuthTokens, authContextFromOAuth } from "@openintj/shared";

export const TENCENT_DOCS_OAUTH_AUTHORIZE = "https://docs.qq.com/oauth/v2/authorize";
export const TENCENT_DOCS_OAUTH_TOKEN = "https://docs.qq.com/oauth/v2/token";

export interface TencentDocsOAuthOpts {
  clientId: string;
  clientSecret: string;
  redirectUri: string;
  fetchImpl?: typeof fetch;
  authorizeUrl?: string;
  tokenUrl?: string;
}

export interface TencentDocsOAuthProvider {
  id: "tencent-docs";
  buildAuthorizeUrl: (params: { state: string; scope?: string }) => string;
  exchangeAuthorizationCode: (code: string) => Promise<StoredOAuthTokens>;
  refresh: (refreshToken: string) => Promise<StoredOAuthTokens>;
  toAuthContext: (tokens: StoredOAuthTokens) => AuthContext;
}

interface TokenResponse {
  access_token?: string;
  refresh_token?: string;
  expires_in?: number;
  scope?: string;
  user_id?: string;
  token_type?: string;
}

const parseTokenResponse = (body: TokenResponse, now = Date.now()): StoredOAuthTokens => {
  const accessToken = body.access_token?.trim();
  if (!accessToken) {
    throw new Error("tencent_docs_oauth: token response missing access_token");
  }
  const scopes = body.scope
    ?.split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  return {
    accessToken,
    ...(body.refresh_token?.trim() ? { refreshToken: body.refresh_token.trim() } : {}),
    ...(body.user_id?.trim() ? { openId: body.user_id.trim() } : {}),
    ...(typeof body.expires_in === "number" ? { expiresAt: now + body.expires_in * 1000 } : {}),
    ...(scopes && scopes.length > 0 ? { scopes } : {}),
  };
};

export const createTencentDocsOAuthProvider = (
  opts: TencentDocsOAuthOpts,
): TencentDocsOAuthProvider => {
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  const authorizeUrl = opts.authorizeUrl ?? TENCENT_DOCS_OAUTH_AUTHORIZE;
  const tokenUrl = opts.tokenUrl ?? TENCENT_DOCS_OAUTH_TOKEN;

  const tokenRequest = async (query: Record<string, string>): Promise<StoredOAuthTokens> => {
    if (typeof fetchImpl !== "function") {
      throw new Error("tencent_docs_oauth: fetch unavailable");
    }
    const url = new URL(tokenUrl);
    for (const [k, v] of Object.entries(query)) url.searchParams.set(k, v);
    const res = await fetchImpl(url.toString(), { method: "GET" });
    if (!res.ok) {
      throw new Error(`tencent_docs_oauth: token HTTP ${res.status}`);
    }
    const body = (await res.json()) as TokenResponse;
    return parseTokenResponse(body);
  };

  return {
    id: "tencent-docs",
    buildAuthorizeUrl: ({ state, scope = "all" }) => {
      const url = new URL(authorizeUrl);
      url.searchParams.set("client_id", opts.clientId);
      url.searchParams.set("redirect_uri", opts.redirectUri);
      url.searchParams.set("response_type", "code");
      url.searchParams.set("scope", scope);
      url.searchParams.set("state", state);
      url.searchParams.set("new_login", "1");
      return url.toString();
    },
    exchangeAuthorizationCode: (code) =>
      tokenRequest({
        client_id: opts.clientId,
        client_secret: opts.clientSecret,
        redirect_uri: opts.redirectUri,
        grant_type: "authorization_code",
        code,
      }),
    refresh: (refreshToken) =>
      tokenRequest({
        client_id: opts.clientId,
        client_secret: opts.clientSecret,
        grant_type: "refresh_token",
        refresh_token: refreshToken,
      }),
    toAuthContext: (tokens) =>
      authContextFromOAuth({
        ...(tokens.openId ? { openId: tokens.openId } : {}),
        ...(tokens.scopes ? { scopes: tokens.scopes } : {}),
        ...(typeof tokens.expiresAt === "number" ? { expiresAt: tokens.expiresAt } : {}),
      }),
  };
};

/** Resolve OAuth client config from env (secrets never logged). */
export const tencentDocsOAuthFromEnv = (
  env: NodeJS.ProcessEnv = process.env,
  fetchImpl?: typeof fetch,
): TencentDocsOAuthProvider | undefined => {
  const clientId = env["OPENINTJ_TENCENT_DOCS_CLIENT_ID"]?.trim();
  const clientSecret = env["OPENINTJ_TENCENT_DOCS_CLIENT_SECRET"]?.trim();
  const redirectUri = env["OPENINTJ_TENCENT_DOCS_REDIRECT_URI"]?.trim();
  if (!clientId || !clientSecret || !redirectUri) return undefined;
  return createTencentDocsOAuthProvider({
    clientId,
    clientSecret,
    redirectUri,
    ...(fetchImpl ? { fetchImpl } : {}),
  });
};
