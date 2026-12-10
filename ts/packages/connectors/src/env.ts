import { existsSync, readFileSync } from "node:fs";
import { TENCENT_DOCS_RING_KEY, openCredentialRingFromEnv } from "@openintj/shared";
import { createCalendarConnector } from "./calendar.js";
import { createMailConnector } from "./mail.js";
import { createConnectorsFromMcpConfigs, parseMcpServersConfig } from "./mcp/config.js";
import { createNotesConnector } from "./notes.js";
import { createTencentDocsConnector, resolveTencentDocsSession } from "./tencent-docs.js";
import type { Connector } from "./types.js";

/**
 * Build the env-configured connectors (RFC-016 §1, RFC-017 write opt-in, RFC-022 HTTP MCP).
 * No credentials are written to disk — tokens are read from env at process start:
 * - OPENINTJ_NOTES_DIR    → notes connector
 * - OPENINTJ_CALENDAR_ICS → calendar connector (.ics path)
 * - OPENINTJ_MAIL_MBOX    → mail connector (mbox path)
 * - OPENINTJ_MCP_SERVERS  → JSON array or standard `{ "mcpServers": { ... } }`
 * - OPENINTJ_MCP_CONFIG   → path to standard `mcp.json` file
 * - OPENINTJ_TENCENT_DOCS_TOKEN + CLIENT_ID + OPEN_ID → P3-5 腾讯文档 live（缺任一项则跳过）
 * - OPENINTJ_CREDENTIAL_RING_PATH → OAuth refresh/access（不写进 MCP JSON）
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
  const mcpConfigPath = env["OPENINTJ_MCP_CONFIG"]?.trim();
  if (mcpConfigPath && existsSync(mcpConfigPath)) {
    try {
      const raw = readFileSync(mcpConfigPath, "utf8");
      connectors.push(...createConnectorsFromMcpConfigs(parseMcpServersConfig(raw), env));
    } catch {
      // Malformed mcp.json must never block agent startup; skip it.
    }
  }
  const mcpRaw = env["OPENINTJ_MCP_SERVERS"];
  if (mcpRaw) {
    try {
      connectors.push(...createConnectorsFromMcpConfigs(parseMcpServersConfig(mcpRaw), env));
    } catch {
      // Malformed MCP config must never block agent startup; skip it.
    }
  }
  const ringTokens = openCredentialRingFromEnv(env)?.get(TENCENT_DOCS_RING_KEY);
  const docsSession = resolveTencentDocsSession(env, ringTokens);
  if (docsSession) {
    connectors.push(
      createTencentDocsConnector({
        session: docsSession,
        ...(env["OPENINTJ_TENCENT_DOCS_BASE_URL"]
          ? { baseUrl: env["OPENINTJ_TENCENT_DOCS_BASE_URL"] }
          : {}),
        ...(ringTokens?.openId
          ? {
              auth: {
                principalId: ringTokens.openId,
                source: "oauth",
                ...(ringTokens.scopes ? { scopes: ringTokens.scopes } : {}),
                ...(typeof ringTokens.expiresAt === "number"
                  ? { expiresAt: ringTokens.expiresAt }
                  : {}),
              },
            }
          : {}),
      }),
    );
  }
  return connectors;
};
