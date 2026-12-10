import type { JsonRpcMessage, McpTransport } from "./transport.js";

export const MCP_PROTOCOL_VERSION = "2025-03-26";
export const MCP_SUPPORTED_VERSIONS = ["2025-03-26", "2024-11-05"] as const;

export interface McpServerInfo {
  name: string;
  version?: string;
}

export interface McpServerCapabilities {
  tools?: { listChanged?: boolean };
  resources?: { subscribe?: boolean; listChanged?: boolean };
  prompts?: { listChanged?: boolean };
  logging?: Record<string, unknown>;
}

export interface McpToolInfo {
  name: string;
  description?: string;
  inputSchema?: Record<string, unknown>;
  annotations?: Record<string, unknown>;
}

export interface McpResourceInfo {
  uri: string;
  name: string;
  description?: string;
  mimeType?: string;
  size?: number;
}

export interface McpResourceTemplateInfo {
  uriTemplate: string;
  name: string;
  description?: string;
  mimeType?: string;
}

export interface McpResourceContent {
  uri: string;
  mimeType?: string;
  text?: string;
  blob?: string;
}

export interface McpPromptArgument {
  name: string;
  description?: string;
  required?: boolean;
}

export interface McpPromptInfo {
  name: string;
  description?: string;
  arguments?: McpPromptArgument[];
}

export interface McpPromptMessage {
  role: "user" | "assistant";
  content: McpContentPart;
}

export interface McpPromptResult {
  description?: string;
  messages: McpPromptMessage[];
}

export interface McpContentPart {
  type: string;
  text?: string;
  data?: string;
  mimeType?: string;
  /** data: URL for image/audio/data parts (P1-7). */
  dataUrl?: string;
  /** Embedded resource content when type === "resource". */
  resource?: McpResourceContent;
}

export interface McpCallResult {
  text: string;
  isError: boolean;
  raw: unknown;
  /** Full content array including image/audio/resource/data. */
  content: McpContentPart[];
}

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

export interface McpClientOpts {
  requestTimeoutMs?: number;
  clientInfo?: { name: string; version: string };
  onNotification?: (method: string, params?: unknown) => void;
}

const MAX_PAGES = 50;

const normalizeContentPart = (raw: {
  type: string;
  text?: string;
  data?: string;
  mimeType?: string;
  resource?: McpResourceContent;
}): McpContentPart => {
  if (
    (raw.type === "image" || raw.type === "audio" || raw.type === "data") &&
    typeof raw.data === "string" &&
    raw.data.length > 0
  ) {
    const mime =
      typeof raw.mimeType === "string" && raw.mimeType ? raw.mimeType : "application/octet-stream";
    return {
      type: raw.type,
      data: raw.data,
      mimeType: mime,
      dataUrl: `data:${mime};base64,${raw.data}`,
    };
  }
  if (raw.type === "text" && typeof raw.text === "string") {
    return { type: "text", text: raw.text };
  }
  if (raw.type === "resource" && raw.resource) {
    return {
      type: "resource",
      resource: raw.resource,
      ...(raw.resource.text !== undefined ? { text: raw.resource.text } : {}),
      ...(raw.resource.mimeType ? { mimeType: raw.resource.mimeType } : {}),
    };
  }
  return {
    type: raw.type,
    ...(raw.text !== undefined ? { text: raw.text } : {}),
    ...(raw.mimeType !== undefined ? { mimeType: raw.mimeType } : {}),
  };
};

/**
 * Standard MCP client (2025-03-26 / 2024-11-05):
 * initialize + capability negotiation, ping, tools, resources, prompts, pagination,
 * and server-initiated ping/notification handling.
 */
export class McpClient {
  private nextId = 1;
  private readonly pending = new Map<number, PendingRequest>();
  private initialized = false;
  private _protocolVersion: string = MCP_PROTOCOL_VERSION;
  private _serverInfo: McpServerInfo | undefined;
  private _serverCapabilities: McpServerCapabilities = {};

  constructor(
    private readonly transport: McpTransport,
    private readonly opts: McpClientOpts = {},
  ) {
    transport.onMessage((message) => this.handleMessage(message));
    transport.onClose?.(() => {
      for (const [id, req] of this.pending) {
        clearTimeout(req.timer);
        req.reject(new Error("MCP transport closed"));
        this.pending.delete(id);
      }
    });
  }

  get protocolVersion(): string {
    return this._protocolVersion;
  }

  get serverInfo(): McpServerInfo | undefined {
    return this._serverInfo;
  }

  get serverCapabilities(): McpServerCapabilities {
    return this._serverCapabilities;
  }

  private handleMessage(message: JsonRpcMessage): void {
    // Server-initiated notification (method without id).
    if (message.method && message.id === undefined) {
      this.opts.onNotification?.(message.method, message.params);
      return;
    }
    // Server-initiated request (method with id): respond to ping per MCP spec.
    if (message.method && message.id !== undefined) {
      if (message.method === "ping") {
        this.transport.send({ jsonrpc: "2.0", id: message.id, result: {} });
        return;
      }
      this.transport.send({
        jsonrpc: "2.0",
        id: message.id,
        error: { code: -32601, message: `Method not found: ${message.method}` },
      });
      return;
    }
    // Response to a client request.
    if (message.id === undefined || typeof message.id !== "number") return;
    const req = this.pending.get(message.id);
    if (!req) return;
    this.pending.delete(message.id);
    clearTimeout(req.timer);
    if (message.error) {
      req.reject(new Error(`MCP error ${message.error.code}: ${message.error.message}`));
    } else {
      req.resolve(message.result);
    }
  }

  private request<T>(method: string, params?: unknown): Promise<T> {
    const id = this.nextId++;
    const timeoutMs = this.opts.requestTimeoutMs ?? 30_000;
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`MCP request timed out: ${method} (${timeoutMs}ms)`));
      }, timeoutMs);
      this.pending.set(id, {
        resolve: (value) => resolve(value as T),
        reject,
        timer,
      });
      this.transport.send({
        jsonrpc: "2.0",
        id,
        method,
        ...(params !== undefined ? { params } : {}),
      });
    });
  }

  private notify(method: string, params?: unknown): void {
    this.transport.send({
      jsonrpc: "2.0",
      method,
      ...(params !== undefined ? { params } : {}),
    });
  }

  async initialize(): Promise<void> {
    if (this.initialized) return;
    const res = await this.request<{
      protocolVersion?: string;
      capabilities?: McpServerCapabilities;
      serverInfo?: McpServerInfo;
    }>("initialize", {
      protocolVersion: MCP_PROTOCOL_VERSION,
      capabilities: {},
      clientInfo: this.opts.clientInfo ?? { name: "openintj", version: "0.4.0" },
    });
    if (res?.protocolVersion) this._protocolVersion = res.protocolVersion;
    if (res?.serverInfo) this._serverInfo = res.serverInfo;
    this._serverCapabilities = res?.capabilities ?? {};
    this.notify("notifications/initialized");
    this.initialized = true;
  }

  async ping(): Promise<void> {
    await this.initialize();
    await this.request<Record<string, unknown>>("ping");
  }

  private async paginate<T>(
    method: string,
    extract: (res: Record<string, unknown>) => T[],
  ): Promise<T[]> {
    await this.initialize();
    const all: T[] = [];
    let cursor: string | undefined;
    for (let page = 0; page < MAX_PAGES; page++) {
      const res = await this.request<Record<string, unknown>>(
        method,
        cursor !== undefined ? { cursor } : undefined,
      );
      all.push(...extract(res ?? {}));
      const next = typeof res?.["nextCursor"] === "string" ? res["nextCursor"] : undefined;
      if (!next || next === cursor) break;
      cursor = next;
    }
    return all;
  }

  async listTools(): Promise<McpToolInfo[]> {
    return this.paginate<McpToolInfo>("tools/list", (res) =>
      Array.isArray(res["tools"]) ? (res["tools"] as McpToolInfo[]) : [],
    );
  }

  async callTool(name: string, args: Record<string, unknown>): Promise<McpCallResult> {
    await this.initialize();
    const result = await this.request<{
      content?: Array<{
        type: string;
        text?: string;
        data?: string;
        mimeType?: string;
        resource?: McpResourceContent;
      }>;
      isError?: boolean;
    }>("tools/call", { name, arguments: args });
    const content: McpContentPart[] = (result?.content ?? []).map(normalizeContentPart);
    const textParts = content
      .filter((part) => typeof part.text === "string" && part.text.length > 0)
      .map((part) => part.text as string);
    const dataHints = content
      .filter((part) => part.dataUrl)
      .map(
        (part) => `[${part.type}:${part.mimeType ?? "bin"} dataUrl length=${part.dataUrl!.length}]`,
      );
    const text = [...textParts, ...dataHints].join("\n");
    return { text, isError: result?.isError === true, raw: result, content };
  }

  async listResources(): Promise<McpResourceInfo[]> {
    return this.paginate<McpResourceInfo>("resources/list", (res) =>
      Array.isArray(res["resources"]) ? (res["resources"] as McpResourceInfo[]) : [],
    );
  }

  async listResourceTemplates(): Promise<McpResourceTemplateInfo[]> {
    return this.paginate<McpResourceTemplateInfo>("resources/templates/list", (res) =>
      Array.isArray(res["resourceTemplates"])
        ? (res["resourceTemplates"] as McpResourceTemplateInfo[])
        : [],
    );
  }

  async readResource(uri: string): Promise<McpResourceContent[]> {
    await this.initialize();
    const result = await this.request<{ contents?: McpResourceContent[] }>("resources/read", {
      uri,
    });
    return Array.isArray(result?.contents) ? result.contents : [];
  }

  async listPrompts(): Promise<McpPromptInfo[]> {
    return this.paginate<McpPromptInfo>("prompts/list", (res) =>
      Array.isArray(res["prompts"]) ? (res["prompts"] as McpPromptInfo[]) : [],
    );
  }

  async getPrompt(name: string, args?: Record<string, string>): Promise<McpPromptResult> {
    await this.initialize();
    const result = await this.request<{
      description?: string;
      messages?: Array<{
        role: "user" | "assistant";
        content: {
          type: string;
          text?: string;
          data?: string;
          mimeType?: string;
          resource?: McpResourceContent;
        };
      }>;
    }>("prompts/get", {
      name,
      ...(args && Object.keys(args).length > 0 ? { arguments: args } : {}),
    });
    return {
      ...(result?.description ? { description: result.description } : {}),
      messages: (result?.messages ?? []).map((m) => ({
        role: m.role,
        content: normalizeContentPart(m.content),
      })),
    };
  }

  close(): void {
    this.transport.close();
  }
}
