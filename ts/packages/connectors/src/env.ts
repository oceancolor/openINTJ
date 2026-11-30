import { createCalendarConnector } from "./calendar.js";
import { createMailConnector } from "./mail.js";
import { createMcpConnector } from "./mcp/connector.js";
import { resolveBearerFromEnv } from "./mcp/http-sse-transport.js";
import { createNotesConnector } from "./notes.js";
import { createTencentDocsConnector } from "./tencent-docs.js";
import type { Connector } from "./types.js";

interface McpServerConfig {
  id: string;
  /** Stdio MCP server. */
  command?: string;
  args?: string[];
  env?: Record<string, string>;
  cwd?: string;
  /** P2-5 HTTP/SSE URL (mutually preferred over command when both set: url wins). */
  url?: string;
  /** Name of env var holding bearer token — secret not embedded in JSON. */
  tokenEnv?: string;
  headers?: Record<string, string>;
}

/**
 * Build the env-configured connectors (RFC-016 §1, RFC-017 write opt-in, RFC-022 HTTP MCP).
 * No credentials are written to disk — tokens are read from env at process start:
 * - OPENINTJ_NOTES_DIR    → notes connector
 * - OPENINTJ_CALENDAR_ICS → calendar connector (.ics path)
 * - OPENINTJ_MAIL_MBOX    → mail connector (mbox path)
 * - OPENINTJ_MCP_SERVERS  → JSON [{id, command|url, args?, env?, cwd?, tokenEnv?, headers?}]
 * - OPENINTJ_TENCENT_DOCS_TOKEN → P2-7 腾讯文档（缺省则跳过注册）
 * - OPENINTJ_CONNECTORS_WRITE=1 → writable notes/calendar (+ mail drafts)
 * - OPENINTJ_MAIL_DRAFT_MBOX  → drafts mbox path (requires the write flag)
 */
export const connectorsFromEnv = (env: NodeJS.ProcessEnv = process.env): Connector[] => {
  const connectors: Connector[] = [];
  const writable = env["OPENINTJ_CONNECTORS_WRITE"] === "1";
  const notesDir = env["OPENINTJ_NOTES_DIR"];
  if (notesDir) connectors.push(createNotesConnector({ rootDir: notesDir, writable }));
  const icsPath = env["OPENINTJ_CALENDAR_ICS"];
  if (icsPath) connectors.push(createCalendarConnector({ icsPath, writable }));
  const mboxPath = env["OPENINTJ_MAIL_MBOX"];
  if (mboxPath) {
    const draftMboxPath = env["OPENINTJ_MAIL_DRAFT_MBOX"];
    connectors.push(
      createMailConnector({
        mboxPath,
        ...(writable && draftMboxPath ? { draftMboxPath } : {}),
      }),
    );
  }
  const mcpRaw = env["OPENINTJ_MCP_SERVERS"];
  if (mcpRaw) {
    try {
      const servers = JSON.parse(mcpRaw) as McpServerConfig[];
      for (const server of servers) {
        if (!server.id) continue;
        if (server.url) {
          const bearer = resolveBearerFromEnv(server.tokenEnv, env);
          connectors.push(
            createMcpConnector({
              id: server.id,
              http: {
                url: server.url,
                headers: { ...(server.headers ?? {}), ...(bearer ?? {}) },
              },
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
          }),
        );
      }
    } catch {
      // Malformed MCP config must never block agent startup; skip it.
    }
  }
  const docsToken = env["OPENINTJ_TENCENT_DOCS_TOKEN"]?.trim();
  if (docsToken) {
    connectors.push(
      createTencentDocsConnector({
        accessToken: docsToken,
        ...(env["OPENINTJ_TENCENT_DOCS_BASE_URL"]
          ? { baseUrl: env["OPENINTJ_TENCENT_DOCS_BASE_URL"] }
          : {}),
      }),
    );
  }
  return connectors;
};
