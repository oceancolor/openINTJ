import type { JsonRpcMessage, McpTransport } from "./transport.js";

export interface HttpSseTransportOpts {
  /** MCP HTTP endpoint (Streamable HTTP 2025-03-26 / legacy SSE). */
  url: string;
  /** Static headers (Authorization resolved from env by caller). */
  headers?: Record<string, string>;
  /** Optional fetch override (tests). */
  fetchImpl?: typeof fetch;
}

/**
 * MCP Streamable HTTP / SSE transport (RFC-022 + MCP 2025-03-26):
 * - send(): POST JSON-RPC; tracks `Mcp-Session-Id` header across requests;
 *   accepts `application/json`, `text/event-stream`, or `202 Accepted` (notifications)
 * - optional GET SSE for server→client notifications when supported
 * - close(): sends best-effort `DELETE` with `Mcp-Session-Id` to end the session
 * Credentials must be injected via headers (env/keyring), never written to disk.
 */
export const createHttpSseTransport = (opts: HttpSseTransportOpts): McpTransport => {
  const fetchImpl = opts.fetchImpl ?? globalThis.fetch;
  if (typeof fetchImpl !== "function") {
    throw new Error("createHttpSseTransport requires fetch");
  }
  let messageCb: ((message: JsonRpcMessage) => void) | undefined;
  let closeCb: (() => void) | undefined;
  let closed = false;
  let sessionId: string | undefined;
  let sseAbort: AbortController | undefined;

  const baseHeaders = (): Record<string, string> => ({
    Accept: "application/json, text/event-stream",
    "Content-Type": "application/json",
    ...(sessionId ? { "Mcp-Session-Id": sessionId } : {}),
    ...(opts.headers ?? {}),
  });

  const captureSession = (res: Response): void => {
    const sid = res.headers?.get?.("mcp-session-id") ?? res.headers?.get?.("Mcp-Session-Id");
    if (sid?.trim()) sessionId = sid.trim();
  };

  const emitSseChunk = (chunk: string): void => {
    for (const block of chunk.split(/\r?\n\r?\n/)) {
      const dataLines = block
        .split(/\r?\n/)
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart());
      if (dataLines.length === 0) continue;
      const payload = dataLines.join("\n").trim();
      if (!payload || payload === "[DONE]") continue;
      try {
        messageCb?.(JSON.parse(payload) as JsonRpcMessage);
      } catch {
        // ignore non-JSON SSE noise
      }
    }
  };

  const startSseListen = (): void => {
    if (sseAbort || closed) return;
    sseAbort = new AbortController();
    void (async () => {
      try {
        const res = await fetchImpl(opts.url, {
          method: "GET",
          headers: { ...baseHeaders(), Accept: "text/event-stream" },
          signal: sseAbort.signal,
        });
        if (!res.ok || !res.body) return;
        captureSession(res);
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split(/\r?\n\r?\n/);
          buffer = parts.pop() ?? "";
          for (const part of parts) emitSseChunk(part);
        }
      } catch {
        // SSE listen is best-effort; POST path still works. Do not invoke
        // onClose here — a missing SSE endpoint must not abort pending RPCs.
      }
    })();
  };

  return {
    send(message) {
      if (closed) return;
      startSseListen();
      void (async () => {
        try {
          const res = await fetchImpl(opts.url, {
            method: "POST",
            headers: baseHeaders(),
            body: JSON.stringify(message),
          });
          captureSession(res);
          // 202 Accepted / 204 No Content: normal for JSON-RPC notifications.
          if (res.status === 202 || res.status === 204) return;
          if (!res.ok) {
            if (message.id === undefined) return;
            let detail = `HTTP ${res.status}`;
            try {
              const text = await res.text();
              if (text.trim()) detail = `HTTP ${res.status}: ${text.slice(0, 200)}`;
            } catch {
              // ignore body read error
            }
            messageCb?.({
              jsonrpc: "2.0",
              id: message.id,
              error: { code: -32000, message: detail },
            });
            return;
          }
          const contentType = res.headers?.get?.("content-type") ?? "";
          if (contentType.includes("text/event-stream")) {
            const text = await res.text();
            emitSseChunk(text);
            return;
          }
          const json = (await res.json()) as JsonRpcMessage;
          messageCb?.(json);
        } catch (error) {
          if (message.id === undefined) return;
          messageCb?.({
            jsonrpc: "2.0",
            id: message.id,
            error: {
              code: -32000,
              message: error instanceof Error ? error.message : String(error),
            },
          });
        }
      })();
    },
    onMessage(cb) {
      messageCb = cb;
    },
    onClose(cb) {
      closeCb = cb;
    },
    close() {
      closed = true;
      const activeSession = sessionId;
      sessionId = undefined;
      sseAbort?.abort();
      sseAbort = undefined;
      if (activeSession) {
        void fetchImpl(opts.url, {
          method: "DELETE",
          headers: { ...(opts.headers ?? {}), "Mcp-Session-Id": activeSession },
        }).catch(() => {});
      }
      closeCb?.();
    },
  };
};

/** Resolve Authorization header from env var name (secret never stored in MCP JSON). */
export const resolveBearerFromEnv = (
  envVarName: string | undefined,
  env: NodeJS.ProcessEnv = process.env,
): Record<string, string> | undefined => {
  if (!envVarName?.trim()) return undefined;
  const token = env[envVarName.trim()]?.trim();
  if (!token) return undefined;
  return { Authorization: `Bearer ${token}` };
};
