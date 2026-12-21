#!/usr/bin/env node
import type { EmbedProviderId } from "@openintj/model-runtime";
import { loadOpenintjEnv } from "@openintj/shared";
import { Command } from "commander";
import kleur from "kleur";
import { type LlmProvider, assembleAgentAsync, cliEmbedProvider } from "./agent.js";
import { registerIntjEval } from "./intj-eval-command.js";
import { registerMcpCommands } from "./mcp-command.js";
import { parseProductBehaviorCohort } from "./product-behavior-option.js";

// CLI 是开发者直接调用的入口，最常忘记 export $env:HUNYUAN_API_KEY；
// 把 .env / .env.local 自动注入（不覆盖 shell env），让 cp .env.example .env 真正生效。
if (process.argv[2] !== "eval-intj") loadOpenintjEnv({ logPrefix: "[openintj cli env]" });

const program = new Command();
program
  .name("openintj")
  .description("OpenINTJ Agent — TAO/ReAct 本地优先 Agent 框架")
  .version("0.3.0-alpha.0");

program
  .command("chat")
  .alias("c")
  .description("发起一次 Agent 对话")
  .argument("<query...>", "用户查询（可空格分隔）")
  .option(
    "-p, --provider <provider>",
    "LLM 提供方: auto | ollama | hunyuan | kimi | minimax | glm | mock",
    "auto",
  )
  .option(
    "--embedding-provider <provider>",
    "Embedding 提供方: auto | simple | ollama | xenova | mock",
    cliEmbedProvider("auto"),
  )
  .option("-i, --max-iter <n>", "TAO 宏循环最大轮数", (v: string) => Number.parseInt(v, 10), 1)
  .option("--show-trajectory", "打印完整 trajectory（用于调试）", false)
  .option(
    "--task-pool",
    "为 planning/analysis 启用 RFC-007 TaskPool（自动启用必需的 classifier）",
    false,
  )
  .option("--system <prompt>", "自定义系统提示", "")
  .option(
    "--product-behavior <cohort>",
    "Product Behavior A/B: treatment | control（未指定则沿用 env/default）",
    parseProductBehaviorCohort,
  )
  .action(async (queryParts: string[], rawOpts: unknown) => {
    const opts = rawOpts as {
      provider: LlmProvider;
      embeddingProvider: EmbedProviderId;
      maxIter: number;
      showTrajectory: boolean;
      system: string;
      productBehavior?: boolean;
      taskPool: boolean;
    };
    const query = queryParts.join(" ");
    const agentOpts: Parameters<typeof assembleAgentAsync>[0] = {
      llmProvider: opts.provider,
      embedProvider: opts.embeddingProvider,
      maxTaoIterations: opts.maxIter,
    };
    if (opts.taskPool) agentOpts.enableTaskPool = true;
    if (opts.system) agentOpts.systemPrompt = opts.system;
    if (opts.productBehavior !== undefined) {
      agentOpts.enableProductBehavior = opts.productBehavior;
    }
    const agent = await assembleAgentAsync(agentOpts);
    // P0-6：装配后初始化连接器（MCP 等），与 server/desktop 对齐；失败不阻断对话。
    try {
      await agent.initConnectors();
    } catch (error) {
      process.stderr.write(
        kleur.yellow(
          `[connectors] init failed: ${error instanceof Error ? error.message : String(error)}\n`,
        ),
      );
    }

    const modelRuntime = agent.refreshModelRuntime
      ? await agent.refreshModelRuntime()
      : agent.modelRuntime;
    const status = modelRuntime?.llm ?? agent.llm.getStatus();
    const embedStatus = modelRuntime?.embed;
    process.stderr.write(
      kleur.gray(
        `[llm] provider=${status.provider} mode=${status.mode} status=${status.status}${status.mode === "mock" ? " (visible mock)" : ""}\n`,
      ),
    );
    if (embedStatus) {
      process.stderr.write(
        kleur.gray(
          `[embed] provider=${embedStatus.provider} model=${embedStatus.model} mode=${embedStatus.mode}${embedStatus.fallbackFrom ? ` fallbackFrom=${embedStatus.fallbackFrom}` : ""}\n`,
        ),
      );
    }
    process.stderr.write(
      kleur.gray(
        `[product-behavior] version=${agent.productBehavior.version} cohort=${agent.productBehavior.cohort}\n`,
      ),
    );
    process.stderr.write(
      kleur.gray(
        `[taskpool] requested=${agent.taskPoolActivation.requested} active=${agent.taskPoolActivation.active} classifier=${agent.taskPoolActivation.classifierEnabled} reason=${agent.taskPoolActivation.reason}\n`,
      ),
    );

    const t0 = Date.now();
    const result = await agent.run(query);

    process.stdout.write(`${result.finalAnswer}\n`);

    process.stderr.write(
      kleur.gray(
        `[tao] status=${result.status} taoIter=${result.iterations} reactSteps=${result.reactTotalSteps} duration=${Date.now() - t0}ms taskType=${result.taskType} shader=${result.shaderMode}\n`,
      ),
    );

    if (opts.showTrajectory) {
      process.stderr.write(kleur.cyan("=== trajectory ===\n"));
      for (const t of result.trajectory as ReadonlyArray<(typeof result.trajectory)[number]>) {
        const s = t.state;
        const tag =
          s.type === "thought"
            ? "💭 THOUGHT"
            : s.type === "action"
              ? "⚙️  ACTION "
              : s.type === "observation"
                ? "👁  OBSERVE"
                : "✅ FINAL  ";
        const body =
          s.type === "thought"
            ? s.content
            : s.type === "action"
              ? `${s.tool} ← ${JSON.stringify(s.params)}`
              : s.type === "observation"
                ? `success=${s.toolResult.success} ${
                    s.toolResult.success
                      ? JSON.stringify(s.toolResult.output).slice(0, 200)
                      : s.toolResult.error
                  }`
                : s.answer;
        process.stderr.write(kleur.gray(`  ${tag}  `) + body.slice(0, 200) + "\n");
      }
    }
  });

program
  .command("status")
  .description("查看 LLM/Plane 状态")
  .option(
    "-p, --provider <provider>",
    "LLM 提供方: auto | ollama | hunyuan | kimi | minimax | glm | mock",
    "auto",
  )
  .option(
    "--embedding-provider <provider>",
    "Embedding 提供方: auto | simple | ollama | xenova | mock",
    cliEmbedProvider("auto"),
  )
  .option("--task-pool", "显示 TaskPool 激活状态（自动启用 classifier）", false)
  .option(
    "--product-behavior <cohort>",
    "Product Behavior A/B: treatment | control（未指定则沿用 env/default）",
    parseProductBehaviorCohort,
  )
  .action(async (rawOpts: unknown) => {
    const opts = rawOpts as {
      provider: LlmProvider;
      embeddingProvider: EmbedProviderId;
      productBehavior?: boolean;
      taskPool: boolean;
    };
    const agentOpts: Parameters<typeof assembleAgentAsync>[0] = {
      llmProvider: opts.provider,
      embedProvider: opts.embeddingProvider,
    };
    if (opts.productBehavior !== undefined) {
      agentOpts.enableProductBehavior = opts.productBehavior;
    }
    if (opts.taskPool) agentOpts.enableTaskPool = true;
    const agent = await assembleAgentAsync(agentOpts);
    try {
      await agent.initConnectors();
    } catch (error) {
      process.stderr.write(
        kleur.yellow(
          `[connectors] init failed: ${error instanceof Error ? error.message : String(error)}\n`,
        ),
      );
    }
    const modelRuntime = agent.refreshModelRuntime
      ? await agent.refreshModelRuntime()
      : agent.modelRuntime;
    const llm = agent.llm.getStatus();
    const gov = agent.governance.getStats();
    const mem = agent.memory.getStats();
    const out = {
      llm,
      embed: modelRuntime?.embed,
      modelRuntime,
      governance: gov,
      memory: mem,
      productBehavior: agent.productBehavior,
      classifier: agent.classifierStatus,
      taskPool: agent.taskPoolActivation,
      tools: agent.execution.toolHub.list().map((t) => t.name),
    };
    process.stdout.write(`${JSON.stringify(out, null, 2)}\n`);
  });

const memory = program
  .command("memory")
  .description("P2-4 影子记忆候选人审（需 OPENINTJ_DATA_DIR + canonical）");

memory
  .command("status")
  .description("canonical / epoch / 候选计数")
  .action(async () => {
    const agent = await assembleAgentAsync({
      llmProvider: "mock",
      embedProvider: cliEmbedProvider("mock"),
    });
    if (!agent.persistentStore?.canonical) {
      process.stderr.write(
        kleur.yellow(
          "canonical 未启用：设置 OPENINTJ_DATA_DIR 并用 assembleAgentAsync 真持久化后再试。\n",
        ),
      );
      process.exitCode = 2;
      return;
    }
    const status = await agent.persistentStore.memoryStatus();
    process.stdout.write(`${JSON.stringify(status, null, 2)}\n`);
  });

memory
  .command("candidates")
  .description("列出 shadow_only 待审候选")
  .option("--limit <n>", "上限", (v) => Number.parseInt(v, 10), 50)
  .action(async (rawOpts: unknown) => {
    const opts = rawOpts as { limit: number };
    const agent = await assembleAgentAsync({
      llmProvider: "mock",
      embedProvider: cliEmbedProvider("mock"),
    });
    if (!agent.persistentStore?.canonical) {
      process.stderr.write(kleur.yellow("canonical 未启用（需 OPENINTJ_DATA_DIR）。\n"));
      process.exitCode = 2;
      return;
    }
    const candidates = await agent.persistentStore.listMemoryCandidates({
      limit: opts.limit > 0 ? opts.limit : 50,
    });
    process.stdout.write(`${JSON.stringify({ total: candidates.length, candidates }, null, 2)}\n`);
  });

memory
  .command("approve")
  .description("批准候选（晋升生效）")
  .argument("<id>", "candidate id")
  .action(async (id: string) => {
    const agent = await assembleAgentAsync({
      llmProvider: "mock",
      embedProvider: cliEmbedProvider("mock"),
    });
    if (!agent.persistentStore?.canonical) {
      process.stderr.write(kleur.yellow("canonical 未启用（需 OPENINTJ_DATA_DIR）。\n"));
      process.exitCode = 2;
      return;
    }
    try {
      const out = await agent.persistentStore.reviewMemoryCandidate(id, "approve", "cli-user");
      process.stdout.write(`${JSON.stringify(out, null, 2)}\n`);
    } catch (error) {
      process.stderr.write(
        kleur.red(`${error instanceof Error ? error.message : String(error)}\n`),
      );
      process.exitCode = 1;
    }
  });

memory
  .command("reject")
  .description("拒绝候选（dismiss）")
  .argument("<id>", "candidate id")
  .action(async (id: string) => {
    const agent = await assembleAgentAsync({
      llmProvider: "mock",
      embedProvider: cliEmbedProvider("mock"),
    });
    if (!agent.persistentStore?.canonical) {
      process.stderr.write(kleur.yellow("canonical 未启用（需 OPENINTJ_DATA_DIR）。\n"));
      process.exitCode = 2;
      return;
    }
    try {
      const out = await agent.persistentStore.reviewMemoryCandidate(id, "reject", "cli-user");
      process.stdout.write(`${JSON.stringify(out, null, 2)}\n`);
    } catch (error) {
      process.stderr.write(
        kleur.red(`${error instanceof Error ? error.message : String(error)}\n`),
      );
      process.exitCode = 1;
    }
  });

memory
  .command("eval-writer")
  .description("发布 fixture writer 误存率（G5.4 确定性臂）")
  .action(async () => {
    const { createFixtureWriter, evaluateWriter } = await import("@openintj/plane-memory");
    const report = await evaluateWriter(createFixtureWriter());
    const samples = report.totals.samples;
    const rate = samples > 0 ? report.totals.falseWrites / samples : 0;
    const out = {
      arm: "fixture",
      samples,
      falseWrites: report.totals.falseWrites,
      falseWriteRate: rate,
      accuracy: report.totals.accuracy,
      recall: report.totals.recall,
      hits: report.totals.hits,
      misses: report.totals.misses,
      correctNones: report.totals.correctNones,
      publishedAt: new Date().toISOString(),
    };
    process.stdout.write(`${JSON.stringify(out, null, 2)}\n`);
  });

program
  .command("serve")
  .alias("daemon")
  .description(
    "P2-1 常驻 HTTP daemon（默认 127.0.0.1:8788；只读入站 /inbound/v1；非本机须 OPENINTJ_INBOUND_TOKEN）",
  )
  .option("--host <host>", "绑定地址", process.env["HOST"] ?? "127.0.0.1")
  .option(
    "--port <port>",
    "端口",
    (v: string) => Number.parseInt(v, 10),
    Number.parseInt(process.env["PORT"] ?? "8788", 10),
  )
  .option(
    "-p, --provider <provider>",
    "LLM 提供方: auto | ollama | hunyuan | kimi | minimax | glm | mock",
    process.env["LLM_PROVIDER"] ?? "auto",
  )
  .action(async (rawOpts: unknown) => {
    const opts = rawOpts as { host: string; port: number; provider: LlmProvider };
    process.env["HOST"] = opts.host;
    process.env["PORT"] = String(opts.port);
    process.env["LLM_PROVIDER"] = opts.provider;

    const { assertInboundBindSafe, startServer } = await importServe();
    const bindError = assertInboundBindSafe(opts.host);
    if (bindError) {
      process.stderr.write(kleur.red(`${bindError}\n`));
      process.exit(1);
    }

    process.stderr.write(
      kleur.gray(
        `[serve] starting daemon host=${opts.host} port=${opts.port} provider=${opts.provider}\n`,
      ),
    );
    const started = await startServer({
      host: opts.host,
      port: opts.port,
      llmProvider: opts.provider,
      skipEnvLoad: true,
    });

    const shutdown = async (signal: string) => {
      process.stderr.write(kleur.gray(`\n[serve] ${signal} — shutting down\n`));
      try {
        await started.close();
      } catch (error) {
        process.stderr.write(
          kleur.yellow(
            `[serve] close: ${error instanceof Error ? error.message : String(error)}\n`,
          ),
        );
      }
      process.exit(0);
    };
    process.on("SIGINT", () => void shutdown("SIGINT"));
    process.on("SIGTERM", () => void shutdown("SIGTERM"));
  });

/** Resolve server listen helpers: prefer package export, fall back to sibling source (tsx). */
async function importServe(): Promise<{
  assertInboundBindSafe: (host: string, env?: NodeJS.ProcessEnv) => string | undefined;
  startServer: (opts?: {
    host?: string;
    port?: number;
    llmProvider?: LlmProvider;
    skipEnvLoad?: boolean;
  }) => Promise<{ close: () => Promise<void> }>;
}> {
  try {
    const mod = await import("@openintj/server/listen");
    const inbound = await import("@openintj/server/inbound");
    return {
      assertInboundBindSafe: inbound.assertInboundBindSafe,
      startServer: mod.startServer,
    };
  } catch {
    const { pathToFileURL, fileURLToPath } = await import("node:url");
    const { resolve, dirname } = await import("node:path");
    const here = dirname(fileURLToPath(import.meta.url));
    const listenHref = pathToFileURL(resolve(here, "../../server/src/listen.ts")).href;
    const inboundHref = pathToFileURL(resolve(here, "../../server/src/inbound.ts")).href;
    const mod = (await import(listenHref)) as {
      startServer: (opts?: {
        host?: string;
        port?: number;
        llmProvider?: LlmProvider;
        skipEnvLoad?: boolean;
      }) => Promise<{ close: () => Promise<void> }>;
    };
    const inbound = (await import(inboundHref)) as {
      assertInboundBindSafe: (host: string, env?: NodeJS.ProcessEnv) => string | undefined;
    };
    return {
      assertInboundBindSafe: inbound.assertInboundBindSafe,
      startServer: mod.startServer,
    };
  }
}

registerIntjEval(program);
registerMcpCommands(program);

program.parseAsync().catch((err) => {
  console.error(kleur.red("[error]"), err);
  process.exit(1);
});
