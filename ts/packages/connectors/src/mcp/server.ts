import type { Readable, Writable } from "node:stream";
import {
  MCP_PROTOCOL_VERSION,
  type McpContentPart,
  type McpPromptInfo,
  type McpPromptResult,
  type McpResourceContent,
  type McpResourceInfo,
  type McpResourceTemplateInfo,
  type McpServerCapabilities,
  type McpServerInfo,
  type McpToolInfo,
} from "./client.js";
import type { JsonRpcMessage, McpTransport } from "./transport.js";

export interface McpServerTool {
  info: McpToolInfo;
  handler: (args: Record<string, unknown>) => Promise<unknown> | unknown;
}

export interface McpServerResource {
  info: McpResourceInfo;
  read: () => Promise<McpResourceContent | McpResourceContent[]> | McpResourceContent;
}

export interface McpServerPrompt {
  info: McpPromptInfo;
  get: (args: Record<string, string>) => Promise<McpPromptResult> | McpPromptResult;
}

export interface McpServerOpts {
  serverInfo?: McpServerInfo;
  tools?: readonly McpServerTool[];
  resources?: readonly McpServerResource[];
  resourceTemplates?: readonly McpResourceTemplateInfo[];
  readResource?: (uri: string) => Promise<McpResourceContent[] | undefined>;
  prompts?: readonly McpServerPrompt[];
}

const isToolContentResult = (
  value: unknown,
): value is { content: McpContentPart[]; isError?: boolean } =>
  typeof value === "object" &&
  value !== null &&
  Array.isArray((value as { content?: unknown }).content);

const toToolResult = (value: unknown): { content: McpContentPart[]; isError?: boolean } => {
  if (isToolContentResult(value)) return value;
  const text = typeof value === "string" ? value : JSON.stringify(value ?? null, null, 2);
  return { content: [{ type: "text", text }] };
};

/**
 * Standard MCP Server (JSON-RPC 2.0, MCP 2025-03-26 / 2024-11-05):
 * exposes OpenINTJ tools, resources, and prompts to any MCP Host
 * (Cursor, Claude Desktop, IDEs, CLI clients).
 */
export class McpServer {
  private readonly tools = new Map<string, McpServerTool>();
  private readonly resources = new Map<string, McpServerResource>();
  private readonly prompts = new Map<string, McpServerPrompt>();
  private readonly resourceTemplates: McpResourceTemplateInfo[];
  private readonly readResourceFallback:
    | ((uri: string) => Promise<McpResourceContent[] | undefined>)
    | undefined;
  private readonly serverInfo: McpServerInfo;
  private transport: McpTransport | undefined;

  constructor(opts: McpServerOpts = {}) {
    this.serverInfo = opts.serverInfo ?? { name: "openintj", version: "0.4.0" };
    this.resourceTemplates = [...(opts.resourceTemplates ?? [])];
    this.readResourceFallback = opts.readResource;
    for (const tool of opts.tools ?? []) this.tools.set(tool.info.name, tool);
    for (const resource of opts.resources ?? []) this.resources.set(resource.info.uri, resource);
    for (const prompt of opts.prompts ?? []) this.prompts.set(prompt.info.name, prompt);
  }

  registerTool(tool: McpServerTool): void {
    this.tools.set(tool.info.name, tool);
    this.transport?.send({ jsonrpc: "2.0", method: "notifications/tools/list_changed" });
  }

  registerResource(resource: McpServerResource): void {
    this.resources.set(resource.info.uri, resource);
    this.transport?.send({ jsonrpc: "2.0", method: "notifications/resources/list_changed" });
  }

  registerPrompt(prompt: McpServerPrompt): void {
    this.prompts.set(prompt.info.name, prompt);
    this.transport?.send({ jsonrpc: "2.0", method: "notifications/prompts/list_changed" });
  }

  private capabilities(): McpServerCapabilities {
    const caps: McpServerCapabilities = {};
    if (this.tools.size > 0) caps.tools = { listChanged: true };
    if (this.resources.size > 0 || this.resourceTemplates.length > 0 || this.readResourceFallback) {
      caps.resources = { listChanged: true };
    }
    if (this.prompts.size > 0) caps.prompts = { listChanged: true };
    return caps;
  }

  connect(transport: McpTransport): void {
    this.transport = transport;
    transport.onMessage((message) => {
      void this.handleMessage(message);
    });
  }

  close(): void {
    this.transport?.close();
    this.transport = undefined;
  }

  private reply(id: number | string, result: unknown): void {
    this.transport?.send({ jsonrpc: "2.0", id, result });
  }

  private replyError(id: number | string, code: number, message: string): void {
    this.transport?.send({ jsonrpc: "2.0", id, error: { code, message } });
  }

  private async handleMessage(message: JsonRpcMessage): Promise<void> {
    if (!message.method) return;
    // Notifications have no id and expect no reply.
    if (message.id === undefined) return;
    const id = message.id;
    const params =
      message.params && typeof message.params === "object"
        ? (message.params as Record<string, unknown>)
        : {};

    try {
      switch (message.method) {
        case "initialize": {
          const requestedVersion =
            typeof params["protocolVersion"] === "string"
              ? params["protocolVersion"]
              : MCP_PROTOCOL_VERSION;
          const protocolVersion =
            requestedVersion === "2024-11-05" ? "2024-11-05" : MCP_PROTOCOL_VERSION;
          this.reply(id, {
            protocolVersion,
            capabilities: this.capabilities(),
            serverInfo: this.serverInfo,
          });
          return;
        }
        case "ping": {
          this.reply(id, {});
          return;
        }
        case "tools/list": {
          this.reply(id, {
            tools: [...this.tools.values()].map((t) => t.info),
          });
          return;
        }
        case "tools/call": {
          const name = typeof params["name"] === "string" ? params["name"] : "";
          const tool = this.tools.get(name);
          if (!tool) {
            this.replyError(id, -32602, `Unknown tool: ${name}`);
            return;
          }
          const args =
            params["arguments"] && typeof params["arguments"] === "object"
              ? (params["arguments"] as Record<string, unknown>)
              : {};
          try {
            const output = await tool.handler(args);
            this.reply(id, toToolResult(output));
          } catch (error) {
            this.reply(id, {
              content: [
                {
                  type: "text",
                  text: error instanceof Error ? error.message : String(error),
                },
              ],
              isError: true,
            });
          }
          return;
        }
        case "resources/list": {
          this.reply(id, {
            resources: [...this.resources.values()].map((r) => r.info),
          });
          return;
        }
        case "resources/templates/list": {
          this.reply(id, { resourceTemplates: this.resourceTemplates });
          return;
        }
        case "resources/read": {
          const uri = typeof params["uri"] === "string" ? params["uri"] : "";
          if (!uri) {
            this.replyError(id, -32602, "uri is required");
            return;
          }
          const registered = this.resources.get(uri);
          if (registered) {
            const data = await registered.read();
            const contents = Array.isArray(data) ? data : [data];
            this.reply(id, { contents });
            return;
          }
          if (this.readResourceFallback) {
            const contents = await this.readResourceFallback(uri);
            if (contents) {
              this.reply(id, { contents });
              return;
            }
          }
          this.replyError(id, -32002, `Resource not found: ${uri}`);
          return;
        }
        case "prompts/list": {
          this.reply(id, {
            prompts: [...this.prompts.values()].map((p) => p.info),
          });
          return;
        }
        case "prompts/get": {
          const name = typeof params["name"] === "string" ? params["name"] : "";
          const prompt = this.prompts.get(name);
          if (!prompt) {
            this.replyError(id, -32602, `Unknown prompt: ${name}`);
            return;
          }
          const rawArgs =
            params["arguments"] && typeof params["arguments"] === "object"
              ? (params["arguments"] as Record<string, unknown>)
              : {};
          const args: Record<string, string> = {};
          for (const [k, v] of Object.entries(rawArgs)) args[k] = String(v ?? "");
          const rendered = await prompt.get(args);
          this.reply(id, rendered);
          return;
        }
        default: {
          this.replyError(id, -32601, `Method not found: ${message.method}`);
        }
      }
    } catch (error) {
      this.replyError(id, -32603, error instanceof Error ? error.message : String(error));
    }
  }
}

/**
 * Stdio server transport: reads newline-delimited JSON-RPC from `input` (default stdin)
 * and writes responses to `output` (default stdout).
 */
export const createStdioServerTransport = (
  input: Readable = process.stdin,
  output: Writable = process.stdout,
): McpTransport => {
  let buffer = "";
  let messageCb: ((message: JsonRpcMessage) => void) | undefined;
  let closeCb: (() => void) | undefined;

  const onData = (chunk: Buffer | string): void => {
    buffer += typeof chunk === "string" ? chunk : chunk.toString("utf8");
    for (;;) {
      const nl = buffer.indexOf("\n");
      if (nl < 0) break;
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (!line) continue;
      try {
        messageCb?.(JSON.parse(line) as JsonRpcMessage);
      } catch {
        // Malformed line on stdin → JSON-RPC parse error.
        output.write(
          `${JSON.stringify({ jsonrpc: "2.0", id: null, error: { code: -32700, message: "Parse error" } })}\n`,
        );
      }
    }
  };
  const onEnd = (): void => closeCb?.();

  input.on("data", onData);
  input.on("end", onEnd);
  input.on("close", onEnd);

  return {
    send(message) {
      output.write(`${JSON.stringify(message)}\n`);
    },
    onMessage(cb) {
      messageCb = cb;
    },
    onClose(cb) {
      closeCb = cb;
    },
    close() {
      input.off("data", onData);
      input.off("end", onEnd);
      input.off("close", onEnd);
      closeCb?.();
    },
  };
};
