import type { Connector, ConnectorTool } from "../types.js";
import { McpClient } from "./client.js";
import { type HttpSseTransportOpts, createHttpSseTransport } from "./http-sse-transport.js";
import { type McpTransport, type StdioTransportOpts, createStdioTransport } from "./transport.js";

export interface McpConnectorOpts {
  /** Server id; becomes the tool namespace `mcp_<id>_*`. */
  id: string;
  displayName?: string;
  /** Stdio launch config. Exactly one of stdio / http / transport. */
  stdio?: StdioTransportOpts;
  /** P2-5 HTTP/SSE endpoint (credentials via headers only). */
  http?: HttpSseTransportOpts;
  /** Pre-built transport (tests / embedded servers). */
  transport?: McpTransport;
  requestTimeoutMs?: number;
}

const sanitize = (value: string): string => value.replace(/[^a-zA-Z0-9_]/g, "_");

/**
 * MCP connector: discovers a server's tools, resources, and prompts during init()
 * and registers them namespaced into ToolHub.
 * - Tools: `mcp_<id>_<tool>` (unknown semantics → default `write` risk under RFC-013)
 * - Resources (when server advertises `capabilities.resources`):
 *   `mcp_<id>_list_resources`, `mcp_<id>_read_resource` (read-only / idempotent)
 * - Prompts (when server advertises `capabilities.prompts`):
 *   `mcp_<id>_list_prompts`, `mcp_<id>_get_prompt` (read-only / idempotent)
 */
export const createMcpConnector = (opts: McpConnectorOpts): Connector => {
  const displayName = opts.displayName ?? `MCP: ${opts.id}`;
  const prefix = `mcp_${sanitize(opts.id)}`;
  let client: McpClient | undefined;
  let tools: ConnectorTool[] = [];
  let failure: string | undefined;

  const buildStandardTools = (mcp: McpClient): ConnectorTool[] => {
    const extra: ConnectorTool[] = [];
    const caps = mcp.serverCapabilities;
    if (caps.resources) {
      extra.push(
        {
          descriptor: {
            name: `${prefix}_list_resources`,
            description: `List MCP resources exposed by server ${opts.id}`,
            inputSchema: { type: "object", properties: {} },
            outputSchema: {},
            permissions: ["mcp.resource.read"],
            idempotent: true,
            errorSemantics: "fail_fast",
            timeoutS: 30,
          },
          handler: async () => {
            const resources = await mcp.listResources();
            return { resources };
          },
        },
        {
          descriptor: {
            name: `${prefix}_read_resource`,
            description: `Read an MCP resource URI from server ${opts.id}`,
            inputSchema: {
              type: "object",
              properties: {
                uri: { type: "string", description: "Resource URI to read" },
              },
              required: ["uri"],
            },
            outputSchema: {},
            permissions: ["mcp.resource.read"],
            idempotent: true,
            errorSemantics: "fail_fast",
            timeoutS: 30,
          },
          handler: async (params) => {
            const uri = String(params["uri"] ?? "").trim();
            if (!uri) throw new Error("uri is required");
            const contents = await mcp.readResource(uri);
            return { uri, contents };
          },
        },
      );
    }
    if (caps.prompts) {
      extra.push(
        {
          descriptor: {
            name: `${prefix}_list_prompts`,
            description: `List MCP prompts exposed by server ${opts.id}`,
            inputSchema: { type: "object", properties: {} },
            outputSchema: {},
            permissions: ["mcp.prompt.read"],
            idempotent: true,
            errorSemantics: "fail_fast",
            timeoutS: 30,
          },
          handler: async () => {
            const prompts = await mcp.listPrompts();
            return { prompts };
          },
        },
        {
          descriptor: {
            name: `${prefix}_get_prompt`,
            description: `Fetch a rendered MCP prompt from server ${opts.id}`,
            inputSchema: {
              type: "object",
              properties: {
                name: { type: "string", description: "Prompt name" },
                arguments: {
                  type: "object",
                  description: "Optional string arguments for the prompt",
                },
              },
              required: ["name"],
            },
            outputSchema: {},
            permissions: ["mcp.prompt.read"],
            idempotent: true,
            errorSemantics: "fail_fast",
            timeoutS: 30,
          },
          handler: async (params) => {
            const name = String(params["name"] ?? "").trim();
            if (!name) throw new Error("name is required");
            const rawArgs = params["arguments"];
            const args: Record<string, string> = {};
            if (rawArgs && typeof rawArgs === "object" && !Array.isArray(rawArgs)) {
              for (const [k, v] of Object.entries(rawArgs as Record<string, unknown>)) {
                args[k] = String(v ?? "");
              }
            }
            return mcp.getPrompt(name, args);
          },
        },
      );
    }
    return extra;
  };

  const discoverTools = async (mcp: McpClient): Promise<ConnectorTool[]> => {
    await mcp.initialize();
    const discovered = await mcp.listTools();
    const mapped: ConnectorTool[] = discovered.map((tool) => ({
      descriptor: {
        name: `${prefix}_${sanitize(tool.name)}`,
        description: tool.description ?? `MCP tool ${tool.name} (server ${opts.id})`,
        inputSchema: tool.inputSchema ?? {},
        outputSchema: {},
        // Unknown semantics: not filesystem.read, not idempotent → the
        // RFC-013 classifier defaults this to `write` (approval-gated).
        permissions: ["mcp.tool"],
        idempotent: false,
        errorSemantics: "fail_fast",
        timeoutS: 60,
      },
      handler: async (params) => {
        const result = await mcp.callTool(tool.name, params);
        if (result.isError) throw new Error(result.text || `MCP tool failed: ${tool.name}`);
        // P1-7：透传 content/raw，避免 Blender 截图等 image/data 丢失。
        return {
          text: result.text,
          content: result.content,
          raw: result.raw,
        };
      },
    }));
    const existingNames = new Set(mapped.map((t) => t.descriptor.name));
    for (const extra of buildStandardTools(mcp)) {
      if (!existingNames.has(extra.descriptor.name)) mapped.push(extra);
    }
    return mapped;
  };

  const ensureClient = (): McpClient => {
    if (client) return client;
    const transport =
      opts.transport ??
      (opts.http
        ? createHttpSseTransport(opts.http)
        : opts.stdio
          ? createStdioTransport(opts.stdio)
          : (() => {
              throw new Error("MCP connector requires stdio, http, or transport");
            })());
    client = new McpClient(transport, {
      ...(opts.requestTimeoutMs ? { requestTimeoutMs: opts.requestTimeoutMs } : {}),
      onNotification: (method) => {
        if (method === "notifications/tools/list_changed" && client) {
          void discoverTools(client)
            .then((next) => {
              tools = next;
            })
            .catch(() => {});
        }
      },
    });
    return client;
  };

  return {
    id: `mcp-${opts.id}`,
    displayName,
    async init() {
      try {
        const mcp = ensureClient();
        tools = await discoverTools(mcp);
        failure = undefined;
      } catch (e) {
        failure = (e as Error).message;
        tools = [];
        throw e;
      }
    },
    tools: () => tools,
    status: () => ({
      id: `mcp-${opts.id}`,
      displayName,
      ok: failure === undefined,
      ...(failure ? { detail: failure } : {}),
      toolCount: tools.length,
    }),
    close() {
      client?.close();
      client = undefined;
    },
  };
};
