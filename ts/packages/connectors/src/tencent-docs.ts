/**
 * P3-5 / RFC-024: Tencent Docs live connector (list + get metadata).
 * Auth: Access-Token + Client-Id + Open-Id (not a single Bearer).
 * Fail-closed without a complete session; evidence includes contentHash.
 */
import { createHash } from "node:crypto";
import {
  type AuthContext,
  type StoredOAuthTokens,
  TENCENT_DOCS_RING_KEY,
  openCredentialRingFromEnv,
} from "@openintj/shared";
import { createTencentDocsOAuthProvider } from "./oauth/tencent-docs-oauth.js";
import type { Connector, ConnectorTool } from "./types.js";

export interface TencentDocsSession {
  accessToken: string;
  clientId: string;
  openId: string;
}

export interface TencentDocsConnectorOpts {
  session?: TencentDocsSession;
  /** Optional API host; default https://docs.qq.com */
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  /** Optional principal for status / tooling. */
  auth?: AuthContext;
}

const DEFAULT_BASE = "https://docs.qq.com";

export const resolveTencentDocsSession = (
  env: NodeJS.ProcessEnv = process.env,
  tokens?: StoredOAuthTokens,
): TencentDocsSession | undefined => {
  const accessToken =
    tokens?.accessToken?.trim() || env["OPENINTJ_TENCENT_DOCS_TOKEN"]?.trim() || "";
  const clientId = env["OPENINTJ_TENCENT_DOCS_CLIENT_ID"]?.trim() || "";
  const openId = tokens?.openId?.trim() || env["OPENINTJ_TENCENT_DOCS_OPEN_ID"]?.trim() || "";
  if (!accessToken || !clientId || !openId) return undefined;
  return { accessToken, clientId, openId };
};

const authHeaders = (session: TencentDocsSession): Record<string, string> => ({
  "Access-Token": session.accessToken,
  "Client-Id": session.clientId,
  "Open-Id": session.openId,
  Accept: "application/json",
});

const evidence = (payload: Record<string, unknown>) => {
  const contentHash = createHash("sha256")
    .update(JSON.stringify(payload))
    .digest("hex")
    .slice(0, 16);
  return { ...payload, contentHash, ok: true as const };
};

/**
 * Live Tencent Docs connector. Missing session → status not ok + empty tools.
 */
export const createTencentDocsConnector = (opts: TencentDocsConnectorOpts = {}): Connector => {
  const displayName = "Tencent Docs";
  const baseUrl = (opts.baseUrl ?? DEFAULT_BASE).replace(/\/$/, "");
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  const session = opts.session;
  const failure: string | undefined = session
    ? undefined
    : "missing Tencent Docs session (token + clientId + openId; fail-closed)";

  const tools: ConnectorTool[] = [
    {
      descriptor: {
        name: "tencent_docs_list",
        description: "List Tencent Docs in a folder (requires OAuth session)",
        inputSchema: {
          type: "object",
          properties: {
            folderId: { type: "string" },
            limit: { type: "number" },
            start: { type: "number" },
          },
        },
        outputSchema: {},
        permissions: ["tencent_docs.read"],
        idempotent: true,
        errorSemantics: "fail_fast",
        timeoutS: 30,
      },
      handler: async (params) => {
        if (!session) {
          throw new Error("tencent_docs: not configured (OAuth session required)");
        }
        if (typeof fetchImpl !== "function") {
          throw new Error("tencent_docs: fetch unavailable");
        }
        const folderId =
          typeof params["folderId"] === "string" && params["folderId"].trim()
            ? params["folderId"].trim()
            : "/";
        const limit = typeof params["limit"] === "number" ? params["limit"] : 20;
        const start = typeof params["start"] === "number" ? params["start"] : 0;
        const path = `/openapi/drive/v2/folders/${encodeURIComponent(folderId)}`;
        const url = `${baseUrl}${path}?sortType=browse&asc=0&start=${start}&limit=${limit}`;
        try {
          const res = await fetchImpl(url, { headers: authHeaders(session) });
          if (!res.ok) {
            throw new Error(`tencent_docs list HTTP ${res.status}`);
          }
          const body = (await res.json()) as { ret?: number; msg?: string; data?: unknown };
          if (typeof body.ret === "number" && body.ret !== 0) {
            throw new Error(`tencent_docs list ret=${body.ret} ${body.msg ?? ""}`.trim());
          }
          return evidence({
            folderId,
            docs: body.data ?? body,
            source: "live",
          });
        } catch (error) {
          throw new Error(
            `tencent_docs list failed: ${error instanceof Error ? error.message : String(error)}`,
          );
        }
      },
    },
    {
      descriptor: {
        name: "tencent_docs_get",
        description: "Get Tencent Doc metadata by file id (requires OAuth session)",
        inputSchema: {
          type: "object",
          properties: { docId: { type: "string" } },
          required: ["docId"],
        },
        outputSchema: {},
        permissions: ["tencent_docs.read"],
        idempotent: true,
        errorSemantics: "fail_fast",
        timeoutS: 30,
      },
      handler: async (params) => {
        if (!session) {
          throw new Error("tencent_docs: not configured (OAuth session required)");
        }
        if (typeof fetchImpl !== "function") {
          throw new Error("tencent_docs: fetch unavailable");
        }
        const docId = String(params["docId"] ?? "").trim();
        if (!docId) throw new Error("docId required");
        const docUrl = `https://docs.qq.com/doc/${encodeURIComponent(docId)}`;
        const url = `${baseUrl}/openapi/drive/v2/files/${encodeURIComponent(docId)}/metadata`;
        try {
          const res = await fetchImpl(url, { headers: authHeaders(session) });
          if (!res.ok) {
            throw new Error(`tencent_docs get HTTP ${res.status}`);
          }
          const body = (await res.json()) as { ret?: number; msg?: string; data?: unknown };
          if (typeof body.ret === "number" && body.ret !== 0) {
            throw new Error(`tencent_docs get ret=${body.ret} ${body.msg ?? ""}`.trim());
          }
          return evidence({
            docId,
            docUrl,
            metadata: body.data ?? body,
            source: "live",
          });
        } catch (error) {
          throw new Error(
            `tencent_docs get failed: ${error instanceof Error ? error.message : String(error)}`,
          );
        }
      },
    },
  ];

  return {
    id: "tencent-docs",
    displayName,
    tools: () => (failure ? [] : tools),
    status: () => ({
      id: "tencent-docs",
      displayName,
      ok: failure === undefined,
      ...(failure ? { detail: failure } : {}),
      toolCount: failure ? 0 : tools.length,
      ...(opts.auth ? { principalId: opts.auth.principalId, authSource: opts.auth.source } : {}),
    }),
  };
};

/** Build connector from env + optional credential ring (refresh if expired). */
export const createTencentDocsConnectorFromEnv = async (
  env: NodeJS.ProcessEnv = process.env,
  fetchImpl?: typeof fetch,
): Promise<Connector | undefined> => {
  const ring = openCredentialRingFromEnv(env);
  let tokens = ring?.get(TENCENT_DOCS_RING_KEY);
  const clientId = env["OPENINTJ_TENCENT_DOCS_CLIENT_ID"]?.trim();
  const clientSecret = env["OPENINTJ_TENCENT_DOCS_CLIENT_SECRET"]?.trim();
  const redirectUri =
    env["OPENINTJ_TENCENT_DOCS_REDIRECT_URI"]?.trim() || "https://localhost/oauth/callback";

  if (
    tokens?.refreshToken &&
    clientId &&
    clientSecret &&
    typeof tokens.expiresAt === "number" &&
    tokens.expiresAt < Date.now() + 60_000
  ) {
    try {
      const oauth = createTencentDocsOAuthProvider({
        clientId,
        clientSecret,
        redirectUri,
        ...(fetchImpl ? { fetchImpl } : {}),
      });
      tokens = await oauth.refresh(tokens.refreshToken);
      ring?.set(TENCENT_DOCS_RING_KEY, tokens);
    } catch {
      // Fail closed: keep stale tokens out of session resolution below if unusable.
      tokens = undefined;
    }
  }

  const session = resolveTencentDocsSession(env, tokens);
  if (!session) return undefined;

  const auth =
    tokens?.openId || env["OPENINTJ_TENCENT_DOCS_OPEN_ID"]
      ? {
          principalId: tokens?.openId || env["OPENINTJ_TENCENT_DOCS_OPEN_ID"]!,
          source: "oauth" as const,
          ...(tokens?.scopes ? { scopes: tokens.scopes } : {}),
          ...(typeof tokens?.expiresAt === "number" ? { expiresAt: tokens.expiresAt } : {}),
        }
      : undefined;

  return createTencentDocsConnector({
    session,
    ...(env["OPENINTJ_TENCENT_DOCS_BASE_URL"]
      ? { baseUrl: env["OPENINTJ_TENCENT_DOCS_BASE_URL"] }
      : {}),
    ...(fetchImpl ? { fetchImpl } : {}),
    ...(auth ? { auth } : {}),
  });
};

/** Test helper: connector that always exposes tools (session optional) for unit tests. */
export const createTencentDocsConnectorForTest = (
  opts: TencentDocsConnectorOpts & {
    exposeWithoutSession?: boolean;
    accessToken?: string;
  } = {},
): Connector => {
  if (opts.exposeWithoutSession) {
    const session: TencentDocsSession = opts.session ?? {
      accessToken: opts.accessToken ?? "test-token",
      clientId: "test-client",
      openId: "test-open",
    };
    return createTencentDocsConnector({ ...opts, session });
  }
  return createTencentDocsConnector(opts);
};
