import { describe, expect, it } from "vitest";
import { createMcpConnector } from "../src/mcp/connector.js";
import { createHttpSseTransport, resolveBearerFromEnv } from "../src/mcp/http-sse-transport.js";
import { createTencentDocsConnector } from "../src/tencent-docs.js";

describe("P2-5 HTTP/SSE MCP transport", () => {
  it("resolveBearerFromEnv does not invent tokens", () => {
    expect(resolveBearerFromEnv("MISSING", {})).toBeUndefined();
    expect(resolveBearerFromEnv("TOK", { TOK: "abc" })).toEqual({
      Authorization: "Bearer abc",
    });
  });

  it("POST JSON-RPC round-trips via mocked fetch", async () => {
    const fetchImpl: typeof fetch = async (_input, init) => {
      if (init?.method === "GET") {
        return new Response(null, { status: 405 });
      }
      const body = JSON.parse(String(init?.body ?? "{}")) as { id?: number };
      return new Response(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: { ok: true } }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    };
    const transport = createHttpSseTransport({
      url: "http://mcp.test/mcp",
      fetchImpl,
    });
    const got = new Promise((resolve) => {
      transport.onMessage((msg) => resolve(msg));
    });
    transport.send({ jsonrpc: "2.0", id: 1, method: "ping" });
    await expect(got).resolves.toMatchObject({ id: 1, result: { ok: true } });
    transport.close();
  });

  it("MCP connector accepts http opts", async () => {
    const fetchImpl: typeof fetch = async (_input, init) => {
      if (init?.method === "GET") return new Response(null, { status: 405 });
      const body = JSON.parse(String(init?.body ?? "{}")) as { id?: number; method?: string };
      if (body.method === "initialize") {
        return new Response(
          JSON.stringify({
            jsonrpc: "2.0",
            id: body.id,
            result: { protocolVersion: "2024-11-05", capabilities: {}, serverInfo: { name: "t" } },
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      if (body.method === "tools/list") {
        return new Response(
          JSON.stringify({
            jsonrpc: "2.0",
            id: body.id,
            result: { tools: [{ name: "echo", description: "echo", inputSchema: {} }] },
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ jsonrpc: "2.0", id: body.id, result: {} }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    };
    const connector = createMcpConnector({
      id: "remote",
      http: { url: "http://mcp.test/mcp", fetchImpl },
    });
    await connector.init?.();
    expect(connector.tools().some((t) => t.descriptor.name.includes("echo"))).toBe(true);
    connector.close?.();
  });
});

describe("P2-7 / P3-5 tencent docs connector", () => {
  it("fail-closed without session", () => {
    const c = createTencentDocsConnector({});
    expect(c.status().ok).toBe(false);
    expect(c.tools()).toHaveLength(0);
  });

  it("exposes tools with session; get is live (mock)", async () => {
    const fetchImpl = (async () => ({
      ok: true,
      json: async () => ({ ret: 0, data: { ID: "abc", title: "t" } }),
    })) as unknown as typeof fetch;
    const c = createTencentDocsConnector({
      session: { accessToken: "tok", clientId: "cid", openId: "oid" },
      fetchImpl,
    });
    expect(c.status().ok).toBe(true);
    const get = c.tools().find((t) => t.descriptor.name === "tencent_docs_get");
    expect(get).toBeDefined();
    const out = (await get!.handler({ docId: "abc" })) as {
      contentHash?: string;
      docUrl?: string;
      ok?: boolean;
      source?: string;
    };
    expect(out.contentHash).toBeTruthy();
    expect(out.docUrl).toContain("abc");
    expect(out.ok).toBe(true);
    expect(out.source).toBe("live");
  });
});
