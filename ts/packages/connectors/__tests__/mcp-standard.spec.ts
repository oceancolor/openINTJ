import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  MCP_PROTOCOL_VERSION,
  McpClient,
  McpServer,
  connectorsFromEnv,
  createHttpSseTransport,
  createInMemoryTransportPair,
  createMcpConnector,
  createStdioServerTransport,
  parseMcpServersConfig,
} from "../src/index.js";

describe("MCP standard protocol (Client + Server + Streamable HTTP + Config)", () => {
  const temps: string[] = [];

  afterEach(() => {
    while (temps.length > 0) {
      rmSync(temps.pop()!, { recursive: true, force: true });
    }
  });

  it("negotiates capabilities and runs tools, resources, prompts, and ping end-to-end", async () => {
    const [clientTransport, serverTransport] = createInMemoryTransportPair();
    const server = new McpServer({
      serverInfo: { name: "test-mcp", version: "1.0.0" },
      tools: [
        {
          info: {
            name: "echo",
            description: "Echo text",
            inputSchema: { type: "object", properties: { msg: { type: "string" } } },
          },
          handler: (args) => `echo:${String(args["msg"] ?? "")}`,
        },
        {
          info: { name: "fail_tool", description: "Always fails" },
          handler: () => {
            throw new Error("boom");
          },
        },
      ],
      resources: [
        {
          info: {
            uri: "openintj://workspace/readme",
            name: "README",
            mimeType: "text/markdown",
          },
          read: () => ({
            uri: "openintj://workspace/readme",
            mimeType: "text/markdown",
            text: "# Hello OpenINTJ",
          }),
        },
      ],
      resourceTemplates: [
        {
          uriTemplate: "openintj://memory/{id}",
          name: "Memory Fragment",
          mimeType: "text/plain",
        },
      ],
      readResource: async (uri) => {
        if (uri.startsWith("openintj://memory/")) {
          return [{ uri, mimeType: "text/plain", text: `fragment:${uri.split("/").pop()}` }];
        }
        return undefined;
      },
      prompts: [
        {
          info: {
            name: "summarize",
            description: "Summarize a topic",
            arguments: [{ name: "topic", required: true }],
          },
          get: (args) => ({
            description: "Summary prompt",
            messages: [
              {
                role: "user",
                content: { type: "text", text: `Please summarize: ${args["topic"] ?? ""}` },
              },
            ],
          }),
        },
      ],
    });
    server.connect(serverTransport);

    const client = new McpClient(clientTransport);
    await client.initialize();
    expect(client.protocolVersion).toBe(MCP_PROTOCOL_VERSION);
    expect(client.serverInfo?.name).toBe("test-mcp");
    expect(client.serverCapabilities.tools).toBeDefined();
    expect(client.serverCapabilities.resources).toBeDefined();
    expect(client.serverCapabilities.prompts).toBeDefined();

    await expect(client.ping()).resolves.toBeUndefined();

    const tools = await client.listTools();
    expect(tools.map((t) => t.name)).toEqual(["echo", "fail_tool"]);

    const okRes = await client.callTool("echo", { msg: "mcp" });
    expect(okRes.isError).toBe(false);
    expect(okRes.text).toBe("echo:mcp");

    const errRes = await client.callTool("fail_tool", {});
    expect(errRes.isError).toBe(true);
    expect(errRes.text).toContain("boom");

    const resources = await client.listResources();
    expect(resources).toHaveLength(1);
    expect(resources[0]?.uri).toBe("openintj://workspace/readme");

    const templates = await client.listResourceTemplates();
    expect(templates[0]?.uriTemplate).toBe("openintj://memory/{id}");

    const readme = await client.readResource("openintj://workspace/readme");
    expect(readme[0]?.text).toBe("# Hello OpenINTJ");

    const dynamic = await client.readResource("openintj://memory/42");
    expect(dynamic[0]?.text).toBe("fragment:42");

    const prompts = await client.listPrompts();
    expect(prompts.map((p) => p.name)).toEqual(["summarize"]);

    const rendered = await client.getPrompt("summarize", { topic: "MCP" });
    expect(rendered.messages[0]?.content.text).toBe("Please summarize: MCP");

    client.close();
    server.close();
  });

  it("handles server-initiated ping and paginated tools/list", async () => {
    const [clientTransport, serverTransport] = createInMemoryTransportPair();
    const pongPromise = new Promise<unknown>((resolve) => {
      serverTransport.onMessage((msg) => {
        if (msg.id === "srv-ping" && msg.result !== undefined) {
          resolve(msg.result);
          return;
        }
        if (msg.method === "initialize") {
          serverTransport.send({
            jsonrpc: "2.0",
            id: msg.id!,
            result: {
              protocolVersion: "2024-11-05",
              capabilities: { tools: {} },
              serverInfo: { name: "paged", version: "0.1" },
            },
          });
          return;
        }
        if (msg.method === "tools/list") {
          const cursor = (msg.params as { cursor?: string } | undefined)?.cursor;
          if (!cursor) {
            serverTransport.send({
              jsonrpc: "2.0",
              id: msg.id!,
              result: { tools: [{ name: "t1" }], nextCursor: "page-2" },
            });
          } else {
            serverTransport.send({
              jsonrpc: "2.0",
              id: msg.id!,
              result: { tools: [{ name: "t2" }] },
            });
          }
        }
      });
    });

    const client = new McpClient(clientTransport);
    const tools = await client.listTools();
    expect(client.protocolVersion).toBe("2024-11-05");
    expect(tools.map((t) => t.name)).toEqual(["t1", "t2"]);

    serverTransport.send({ jsonrpc: "2.0", id: "srv-ping", method: "ping" });
    await expect(pongPromise).resolves.toEqual({});
    client.close();
  });

  it("exposes resource and prompt tools automatically via createMcpConnector", async () => {
    const [clientTransport, serverTransport] = createInMemoryTransportPair();
    const server = new McpServer({
      tools: [{ info: { name: "run" }, handler: () => "ok" }],
      resources: [
        {
          info: { uri: "file:///a.txt", name: "a.txt" },
          read: () => ({ uri: "file:///a.txt", text: "alpha" }),
        },
      ],
      prompts: [
        {
          info: { name: "greet" },
          get: () => ({
            messages: [{ role: "user", content: { type: "text", text: "hi" } }],
          }),
        },
      ],
    });
    server.connect(serverTransport);

    const connector = createMcpConnector({ id: "demo", transport: clientTransport });
    await connector.init?.();
    const names = connector.tools().map((t) => t.descriptor.name);
    expect(names).toEqual([
      "mcp_demo_run",
      "mcp_demo_list_resources",
      "mcp_demo_read_resource",
      "mcp_demo_list_prompts",
      "mcp_demo_get_prompt",
    ]);

    const readTool = connector.tools().find((t) => t.descriptor.name === "mcp_demo_read_resource")!;
    const readRes = (await readTool.handler({ uri: "file:///a.txt" })) as {
      contents: Array<{ text?: string }>;
    };
    expect(readRes.contents[0]?.text).toBe("alpha");

    connector.close?.();
    server.close();
  });

  it("tracks Mcp-Session-Id, accepts 202 notifications, and sends DELETE on close", async () => {
    const seenSessions: Array<string | null> = [];
    let deleteCalled = false;

    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      const method = init?.method ?? "GET";
      const headers = new Headers(init?.headers);
      if (method === "GET") {
        return new Response(null, { status: 405 });
      }
      if (method === "DELETE") {
        deleteCalled = headers.get("mcp-session-id") === "sess-123";
        return new Response(null, { status: 204 });
      }
      seenSessions.push(headers.get("mcp-session-id"));
      const body = JSON.parse(String(init?.body ?? "{}")) as { id?: number; method?: string };
      if (body.method === "notifications/initialized") {
        return new Response(null, { status: 202 });
      }
      if (body.method === "initialize") {
        return new Response(
          JSON.stringify({
            jsonrpc: "2.0",
            id: body.id,
            result: {
              protocolVersion: MCP_PROTOCOL_VERSION,
              capabilities: { tools: {} },
              serverInfo: { name: "http-mcp", version: "1.0" },
            },
          }),
          {
            status: 200,
            headers: {
              "content-type": "application/json",
              "Mcp-Session-Id": "sess-123",
            },
          },
        );
      }
      return new Response(
        JSON.stringify({
          jsonrpc: "2.0",
          id: body.id,
          result: { tools: [{ name: "ping_tool" }] },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }) as unknown as typeof fetch;

    const transport = createHttpSseTransport({
      url: "https://mcp.example.com/mcp",
      fetchImpl,
    });
    const client = new McpClient(transport);
    const tools = await client.listTools();
    expect(tools.map((t) => t.name)).toEqual(["ping_tool"]);
    expect(seenSessions).toContain("sess-123");

    client.close();
    await new Promise((r) => setTimeout(r, 20));
    expect(deleteCalled).toBe(true);
  });

  it("parses standard mcpServers object, array format, and OPENINTJ_MCP_CONFIG file", () => {
    const fromStandard = parseMcpServersConfig({
      mcpServers: {
        filesystem: { command: "npx", args: ["-y", "@modelcontextprotocol/server-filesystem"] },
        remote: { url: "https://mcp.example.com", tokenEnv: "MCP_TOKEN" },
        disabled: { command: "node", args: ["off.js"], enabled: false },
      },
    });
    expect(fromStandard.map((s) => s.id)).toEqual(["filesystem", "remote", "disabled"]);

    const fromArray = parseMcpServersConfig([{ id: "local", command: "node", args: ["srv.js"] }]);
    expect(fromArray).toHaveLength(1);

    const dir = mkdtempSync(join(tmpdir(), "openintj-mcp-cfg-"));
    temps.push(dir);
    const cfgPath = join(dir, "mcp.json");
    writeFileSync(
      cfgPath,
      JSON.stringify({
        mcpServers: {
          docs: { url: "https://docs-mcp.example.com" },
          off: { command: "node", args: ["x.js"], enabled: false },
        },
      }),
      "utf8",
    );
    const connectors = connectorsFromEnv({ OPENINTJ_MCP_CONFIG: cfgPath });
    expect(connectors.map((c) => c.id)).toEqual(["mcp-docs"]);
  });

  it("speaks newline-delimited JSON-RPC over stdio server transport", async () => {
    const stdin = new PassThrough();
    const stdout = new PassThrough();
    const chunks: string[] = [];
    stdout.on("data", (d: Buffer) => chunks.push(d.toString("utf8")));

    const server = new McpServer({
      serverInfo: { name: "stdio-srv", version: "0.4.0" },
      tools: [{ info: { name: "hello" }, handler: () => "world" }],
    });
    const transport = createStdioServerTransport(stdin, stdout);
    server.connect(transport);

    stdin.write(
      `${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: MCP_PROTOCOL_VERSION } })}\n`,
    );
    stdin.write(
      `${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "hello", arguments: {} } })}\n`,
    );
    await new Promise((r) => setTimeout(r, 30));

    const lines = chunks
      .join("")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l) as { id?: number; result?: unknown });
    expect(lines).toHaveLength(2);
    expect(lines[0]?.id).toBe(1);
    expect((lines[1]?.result as { content: Array<{ text: string }> }).content[0]?.text).toBe(
      "world",
    );

    server.close();
  });
});
