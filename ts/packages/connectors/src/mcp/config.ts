import type { Connector } from "../types.js";
import { createMcpConnector } from "./connector.js";
import { resolveBearerFromEnv } from "./http-sse-transport.js";

/**
 * Standard MCP server entry supported across env, mcp.json, and Desktop AppConfig.
 * Supports stdio (`command`) and Streamable HTTP / SSE (`url`, wins when both set).
 */
export interface McpServerConfig {
  id: string;
  enabled?: boolean | undefined;
  /** Stdio MCP server executable. */
  command?: string | undefined;
  args?: string[] | undefined;
  env?: Record<string, string> | undefined;
  cwd?: string | undefined;
  /** Streamable HTTP / SSE URL (preferred over command when both set). */
  url?: string | undefined;
  /** Name of env var holding bearer token — secret not embedded in JSON. */
  tokenEnv?: string | undefined;
  headers?: Record<string, string> | undefined;
  requestTimeoutMs?: number | undefined;
}

const asStringRecord = (value: unknown): Record<string, string> | undefined => {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (typeof v === "string") out[k] = v;
  }
  return Object.keys(out).length > 0 ? out : undefined;
};

const normalizeServerEntry = (id: string, raw: unknown): McpServerConfig | undefined => {
  if (!id.trim() || !raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const rec = raw as Record<string, unknown>;
  const url = typeof rec["url"] === "string" && rec["url"].trim() ? rec["url"].trim() : undefined;
  const command =
    typeof rec["command"] === "string" && rec["command"].trim() ? rec["command"].trim() : undefined;
  if (!url && !command) return undefined;
  const args = Array.isArray(rec["args"])
    ? rec["args"].filter((a): a is string => typeof a === "string")
    : undefined;
  const env = asStringRecord(rec["env"]);
  const headers = asStringRecord(rec["headers"]);
  const cwd = typeof rec["cwd"] === "string" && rec["cwd"].trim() ? rec["cwd"].trim() : undefined;
  const tokenEnv =
    typeof rec["tokenEnv"] === "string" && rec["tokenEnv"].trim()
      ? rec["tokenEnv"].trim()
      : undefined;
  const enabled = typeof rec["enabled"] === "boolean" ? rec["enabled"] : undefined;
  const requestTimeoutMs =
    typeof rec["requestTimeoutMs"] === "number" && rec["requestTimeoutMs"] > 0
      ? rec["requestTimeoutMs"]
      : undefined;

  return {
    id: id.trim(),
    ...(enabled !== undefined ? { enabled } : {}),
    ...(command ? { command } : {}),
    ...(args && args.length > 0 ? { args } : {}),
    ...(env ? { env } : {}),
    ...(cwd ? { cwd } : {}),
    ...(url ? { url } : {}),
    ...(tokenEnv ? { tokenEnv } : {}),
    ...(headers ? { headers } : {}),
    ...(requestTimeoutMs ? { requestTimeoutMs } : {}),
  };
};

/**
 * Parse MCP server configurations from any common format:
 * 1. OpenINTJ array: `[{ id, command|url, ... }]`
 * 2. Standard Claude Desktop / Cursor JSON: `{ "mcpServers": { "<id>": { command|url, ... } } }`
 * 3. Direct id-map: `{ "<id>": { command|url, ... } }`
 */
export const parseMcpServersConfig = (raw: unknown): McpServerConfig[] => {
  const input = typeof raw === "string" ? (JSON.parse(raw) as unknown) : raw;
  if (!input || typeof input !== "object") return [];

  if (Array.isArray(input)) {
    const out: McpServerConfig[] = [];
    for (const item of input) {
      if (!item || typeof item !== "object" || Array.isArray(item)) continue;
      const id = (item as Record<string, unknown>)["id"];
      if (typeof id !== "string") continue;
      const normalized = normalizeServerEntry(id, item);
      if (normalized) out.push(normalized);
    }
    return out;
  }

  const obj = input as Record<string, unknown>;
  const mapSource =
    obj["mcpServers"] && typeof obj["mcpServers"] === "object" && !Array.isArray(obj["mcpServers"])
      ? (obj["mcpServers"] as Record<string, unknown>)
      : obj;

  const out: McpServerConfig[] = [];
  for (const [id, entry] of Object.entries(mapSource)) {
    const normalized = normalizeServerEntry(id, entry);
    if (normalized) out.push(normalized);
  }
  return out;
};

/** Build MCP Connector instances from parsed configs (skipping disabled entries). */
export const createConnectorsFromMcpConfigs = (
  configs: readonly McpServerConfig[],
  env: NodeJS.ProcessEnv = process.env,
): Connector[] => {
  const connectors: Connector[] = [];
  for (const server of configs) {
    if (!server.id || server.enabled === false) continue;
    if (server.url) {
      const bearer = resolveBearerFromEnv(server.tokenEnv, env);
      connectors.push(
        createMcpConnector({
          id: server.id,
          http: {
            url: server.url,
            headers: { ...(server.headers ?? {}), ...(bearer ?? {}) },
          },
          ...(server.requestTimeoutMs ? { requestTimeoutMs: server.requestTimeoutMs } : {}),
        }),
      );
      continue;
    }
    if (!server.command) continue;
    connectors.push(
      createMcpConnector({
        id: server.id,
        stdio: {
          command: server.command,
          ...(server.args ? { args: server.args } : {}),
          ...(server.env ? { env: server.env } : {}),
          ...(server.cwd ? { cwd: server.cwd } : {}),
        },
        ...(server.requestTimeoutMs ? { requestTimeoutMs: server.requestTimeoutMs } : {}),
      }),
    );
  }
  return connectors;
};
