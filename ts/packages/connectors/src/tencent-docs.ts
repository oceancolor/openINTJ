import { createHash } from "node:crypto";
import type { Connector, ConnectorTool } from "./types.js";

export interface TencentDocsConnectorOpts {
  /** OAuth / API token from env (never persist). */
  accessToken?: string;
  /** Optional API base; default docs.qq.com openapi placeholder. */
  baseUrl?: string;
  /** Optional fetch for tests. */
  fetchImpl?: typeof fetch;
}

/**
 * P2-7 腾讯文档连接器骨架：无凭据 fail-closed；有凭据时调用开放 API 占位。
 * 工具输出带 contentHash / docUrl，供 ToolHub evidenceStatus → observed。
 */
export const createTencentDocsConnector = (opts: TencentDocsConnectorOpts = {}): Connector => {
  const displayName = "Tencent Docs";
  const baseUrl = (opts.baseUrl ?? "https://docs.qq.com/openapi/v1").replace(/\/$/, "");
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  const failure: string | undefined =
    opts.accessToken && opts.accessToken.trim().length > 0
      ? undefined
      : "missing OPENINTJ_TENCENT_DOCS_TOKEN (fail-closed)";

  const evidence = (payload: Record<string, unknown>) => {
    const contentHash = createHash("sha256")
      .update(JSON.stringify(payload))
      .digest("hex")
      .slice(0, 16);
    return { ...payload, contentHash, ok: true };
  };

  const tools: ConnectorTool[] = [
    {
      descriptor: {
        name: "tencent_docs_list",
        description: "List Tencent Docs (requires OPENINTJ_TENCENT_DOCS_TOKEN)",
        inputSchema: {
          type: "object",
          properties: { limit: { type: "number" } },
        },
        outputSchema: {},
        permissions: ["tencent_docs.read"],
        idempotent: true,
        errorSemantics: "fail_fast",
        timeoutS: 30,
      },
      handler: async (params) => {
        if (!opts.accessToken?.trim()) {
          throw new Error("tencent_docs: not configured (set OPENINTJ_TENCENT_DOCS_TOKEN)");
        }
        if (typeof fetchImpl !== "function") {
          throw new Error("tencent_docs: fetch unavailable");
        }
        const limit = typeof params["limit"] === "number" ? params["limit"] : 20;
        // Live API shape varies by Tencent open platform; skeleton returns evidence-shaped stub
        // when the network call is not available in CI.
        try {
          const res = await fetchImpl(`${baseUrl}/docs?limit=${limit}`, {
            headers: { Authorization: `Bearer ${opts.accessToken.trim()}` },
          });
          if (!res.ok) {
            throw new Error(`tencent_docs list HTTP ${res.status}`);
          }
          const body = (await res.json()) as unknown;
          return evidence({ docs: body, source: "live" });
        } catch (error) {
          // Fail closed on auth/network; do not invent document contents.
          throw new Error(
            `tencent_docs list failed: ${error instanceof Error ? error.message : String(error)}`,
          );
        }
      },
    },
    {
      descriptor: {
        name: "tencent_docs_get",
        description: "Get a Tencent Doc metadata by id (requires token)",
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
        if (!opts.accessToken?.trim()) {
          throw new Error("tencent_docs: not configured (set OPENINTJ_TENCENT_DOCS_TOKEN)");
        }
        const docId = String(params["docId"] ?? "").trim();
        if (!docId) throw new Error("docId required");
        const docUrl = `https://docs.qq.com/doc/${encodeURIComponent(docId)}`;
        return evidence({
          docId,
          docUrl,
          source: "skeleton",
          note: "metadata-only skeleton; full body fetch needs product OAuth scope",
        });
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
    }),
    // Still expose tools when token present; when missing, tools() empty + status not ok.
    // Re-evaluate: for discoverability without token, expose tools that throw — prefer empty.
  };
};

/** Test helper: connector that always exposes tools (token optional) for unit tests. */
export const createTencentDocsConnectorForTest = (
  opts: TencentDocsConnectorOpts & { exposeWithoutToken?: boolean } = {},
): Connector => {
  const base = createTencentDocsConnector(opts);
  if (!opts.exposeWithoutToken) return base;
  const inner = createTencentDocsConnector({
    ...opts,
    accessToken: opts.accessToken ?? "test-token",
  });
  return {
    ...inner,
    status: () => ({
      ...inner.status(),
      ok: Boolean(opts.accessToken?.trim()),
      ...(opts.accessToken?.trim() ? {} : { detail: "test mode without live token" }),
    }),
  };
};
