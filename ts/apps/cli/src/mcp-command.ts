import { readdirSync } from "node:fs";
import { McpServer, type McpServerTool, createStdioServerTransport } from "@openintj/connectors";
import type { Command } from "commander";
import kleur from "kleur";
import { type LlmProvider, assembleAgentAsync, cliEmbedProvider } from "./agent.js";

/**
 * Register `openintj mcp` subcommands:
 * - `openintj mcp serve` — expose OpenINTJ tools, memory, and workspace over stdio MCP.
 * - `openintj mcp list`  — inspect configured MCP connectors and discovered tools.
 */
export const registerMcpCommands = (program: Command): void => {
  const mcp = program
    .command("mcp")
    .description("MCP（Model Context Protocol）标准服务端与客户端检查");

  mcp
    .command("serve")
    .description(
      "以标准 stdio MCP Server 模式运行，向 Cursor / Claude Desktop 等宿主暴露工具与记忆",
    )
    .option("--workspace <dir>", "覆盖工作区根目录（默认 OPENINTJ_WORKSPACE_DIR 或 cwd）")
    .option("-p, --provider <provider>", "LLM 提供方（默认 mock）", "mock")
    .action(async (rawOpts: unknown) => {
      const opts = rawOpts as { workspace?: string; provider: LlmProvider };
      if (opts.workspace) process.env["OPENINTJ_WORKSPACE_DIR"] = opts.workspace;
      const agent = await assembleAgentAsync({
        llmProvider: opts.provider,
        embedProvider: cliEmbedProvider("mock"),
      });
      try {
        await agent.initConnectors();
      } catch (error) {
        process.stderr.write(
          `[openintj mcp] connectors init warning: ${error instanceof Error ? error.message : String(error)}\n`,
        );
      }

      const tools: McpServerTool[] = agent.execution.toolHub.list().map((desc) => ({
        info: {
          name: desc.name,
          description: desc.description,
          inputSchema: desc.inputSchema as Record<string, unknown>,
        },
        handler: async (args) => {
          const outcome = await agent.execution.toolHub.call(desc.name, args);
          if (!outcome.success) {
            throw new Error(outcome.error ?? `tool failed: ${desc.name}`);
          }
          return outcome.output;
        },
      }));

      tools.push({
        info: {
          name: "memory_search",
          description: "Search OpenINTJ memory fragments",
          inputSchema: {
            type: "object",
            properties: {
              query: { type: "string", description: "Search query" },
              topK: { type: "number", description: "Maximum hits (default 5)" },
            },
            required: ["query"],
          },
        },
        handler: async (args) => {
          const query = String(args["query"] ?? "").trim();
          const topK = typeof args["topK"] === "number" && args["topK"] > 0 ? args["topK"] : 5;
          const hits = await agent.memory.retrieve(query, { topK });
          return hits.map((h) => ({
            fragmentId: h.fragment.fragmentId,
            memoryType: h.fragment.memoryType,
            score: h.score,
            content: h.fragment.content,
          }));
        },
      });

      const workspaceRoot = process.env["OPENINTJ_WORKSPACE_DIR"] ?? process.cwd();
      const server = new McpServer({
        serverInfo: { name: "openintj", version: "0.4.0" },
        tools,
        resources: [
          {
            info: {
              uri: "openintj://status",
              name: "OpenINTJ Status",
              description: "Current runtime status (LLM, memory, governance, tools)",
              mimeType: "application/json",
            },
            read: () => ({
              uri: "openintj://status",
              mimeType: "application/json",
              text: JSON.stringify(
                {
                  llm: agent.llm.getStatus(),
                  memory: agent.memory.getStats(),
                  governance: agent.governance.getStats(),
                  workspaceRoot,
                  tools: tools.map((t) => t.info.name),
                },
                null,
                2,
              ),
            }),
          },
          {
            info: {
              uri: "openintj://workspace/files",
              name: "Workspace Root Files",
              description: "Top-level entries in the OpenINTJ workspace",
              mimeType: "application/json",
            },
            read: () => {
              let entries: string[] = [];
              try {
                entries = readdirSync(workspaceRoot);
              } catch {
                entries = [];
              }
              return {
                uri: "openintj://workspace/files",
                mimeType: "application/json",
                text: JSON.stringify({ workspaceRoot, entries }, null, 2),
              };
            },
          },
        ],
        prompts: [
          {
            info: {
              name: "workspace_review",
              description: "Review the current OpenINTJ workspace and summarize risks/next steps",
              arguments: [{ name: "focus", description: "Optional focus area", required: false }],
            },
            get: (args) => ({
              description: "Workspace review prompt",
              messages: [
                {
                  role: "user",
                  content: {
                    type: "text",
                    text: args["focus"]
                      ? `Review the OpenINTJ workspace focusing on: ${args["focus"]}`
                      : "Review the OpenINTJ workspace and list key risks and next steps.",
                  },
                },
              ],
            }),
          },
        ],
      });

      const transport = createStdioServerTransport(process.stdin, process.stdout);
      server.connect(transport);
      process.stderr.write(
        `[openintj mcp] stdio MCP server ready (${tools.length} tools, workspace=${workspaceRoot})\n`,
      );

      const shutdown = (): void => {
        server.close();
        process.exit(0);
      };
      process.on("SIGINT", shutdown);
      process.on("SIGTERM", shutdown);
    });

  mcp
    .command("list")
    .description("检查已配置的 MCP 连接器状态及发现的工具")
    .action(async () => {
      const agent = await assembleAgentAsync({
        llmProvider: "mock",
        embedProvider: cliEmbedProvider("mock"),
      });
      try {
        await agent.initConnectors();
      } catch (error) {
        process.stderr.write(
          kleur.yellow(
            `[mcp] init warning: ${error instanceof Error ? error.message : String(error)}\n`,
          ),
        );
      }
      const connectors = agent.connectors.statuses().filter((c) => c.id.startsWith("mcp-"));
      const mcpTools = agent.execution.toolHub
        .list()
        .map((t) => t.name)
        .filter((n) => n.startsWith("mcp_"));
      process.stdout.write(`${JSON.stringify({ connectors, tools: mcpTools }, null, 2)}\n`);
    });
};
