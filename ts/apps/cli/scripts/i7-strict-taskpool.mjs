/**
 * Strict I7: CLI TaskPool + OPENINTJ_DYNAMIC_PLAN=1 → planning DAG.
 *
 * Two evidence layers (honest grades):
 *  A) Product CLI binary: `openintj chat --task-pool` stderr shows active TaskPool
 *  B) CLI assembleAgent + scripted LLM: dynamicPlanLlm=1 + taskpool.submit/start
 *
 * Run: node --import tsx apps/cli/scripts/i7-strict-taskpool.mjs
 *   (from ts/) or: pnpm --filter @openintj/cli exec node --import tsx scripts/i7-strict-taskpool.mjs
 */
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const artifactRoot = process.env.OPENINTJ_I7_DIR?.trim() || "E:\\forINTJwork\\i7-strict";
mkdirSync(artifactRoot, { recursive: true });
const reportPath = join(artifactRoot, "i7-strict-report.json");
const dataDir = join(artifactRoot, "data");
mkdirSync(dataDir, { recursive: true });

const QUERY = "帮我规划一个 TypeScript CLI 迁移方案，分步骤给出可执行计划";

const PLAN_JSON = JSON.stringify({
  steps: [
    { stepId: "s1", action: "analyze", description: "盘点现状与约束", dependencies: [] },
    { stepId: "s2", action: "design", description: "设计迁移阶段与回滚", dependencies: ["s1"] },
    { stepId: "s3", action: "verify", description: "列出验收清单", dependencies: ["s2"] },
  ],
});

process.env.OPENINTJ_DYNAMIC_PLAN = "1";
process.env.OPENINTJ_DYNAMIC_PLAN_MAX_NODES = "8";
process.env.OPENINTJ_DYNAMIC_PLAN_MAX_DEPTH = "4";
process.env.OPENINTJ_PRODUCT_BEHAVIOR = "0";
// Avoid better-sqlite3 ABI (Electron vs Node): I7 does not need durable memory.
delete process.env.OPENINTJ_DATA_DIR;
process.env.OPENINTJ_DESKTOP_NO_PERSIST = "1";
process.env.OPENINTJ_SKIP_ABI_FIX = "1";
process.env.LLM_PROVIDER = "mock";
process.env.EMBEDDING_PROVIDER = "mock";
process.env.EMBED_PROVIDER = "mock";

const runCliChat = () =>
  new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      [
        "--import",
        "tsx",
        join(here, "../src/index.ts"),
        "chat",
        "--provider",
        "mock",
        "--embedding-provider",
        "mock",
        "--task-pool",
        "--max-iter",
        "1",
        QUERY,
      ],
      {
        env: { ...process.env },
        cwd: join(here, ".."),
        stdio: ["ignore", "pipe", "pipe"],
      },
    );
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => {
      stdout += d.toString();
    });
    child.stderr.on("data", (d) => {
      stderr += d.toString();
    });
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stdout, stderr }));
  });

const main = async () => {
  // Layer A: product CLI surface
  const cli = await runCliChat();
  const taskpoolLine = (cli.stderr.match(/\[taskpool\][^\n]*/)?.[0] ?? "").trim();
  const cliActive = /active=true/.test(taskpoolLine);

  // Layer B: assembleAgent + scripted LLM proving LLM DAG path
  const { assembleAgentAsync } = await import("../src/agent.ts");

  const scriptedLlm = {
    name: "i7-scripted",
    async chat(messages) {
      const blob = messages.map((m) => m.content ?? "").join("\n");
      if (/You are a planning module for OpenINTJ/i.test(blob)) {
        return PLAN_JSON;
      }
      if (/Action-Input|Observation|Available tools|ReAct/i.test(blob)) {
        return "Thought: step complete\nFINAL: I7 node done";
      }
      // classifier / structuring / other
      return JSON.stringify({
        action: "proceed",
        goal: QUERY,
        confidence: 1,
        label: "planning",
      });
    },
    async visionChat(messages, _img, opts) {
      return this.chat(messages, opts);
    },
    getStatus() {
      return {
        provider: "mock",
        model: "i7-scripted",
        available: true,
        mode: "mock",
        status: "connected",
        visionSupported: false,
      };
    },
  };

  const agent = await assembleAgentAsync({
    llmProvider: "mock",
    embedProvider: "mock",
    enableTaskPool: true,
    enableProductBehavior: false,
    maxTaoIterations: 2,
  });

  const events = { submit: 0, start: 0, complete: 0 };
  agent.hooks.on("taskpool.run.submit", () => {
    events.submit += 1;
  });
  agent.hooks.on("taskpool.task.start", () => {
    events.start += 1;
  });
  agent.hooks.on("taskpool.task.complete", () => {
    events.complete += 1;
  });

  const result = await agent.run(QUERY, { llm: scriptedLlm });
  await agent.close?.();

  const metrics = result.metrics ?? {};
  const report = {
    ok: false,
    via: "cli --task-pool + assembleAgent scripted dynamic plan",
    artifactRoot,
    dataDir,
    query: QUERY,
    layerA_cli: {
      code: cli.code,
      taskpoolLine,
      active: cliActive,
      stdoutHead: cli.stdout.slice(0, 240),
      stderrHead: cli.stderr.slice(0, 600),
    },
    layerB_agent: {
      status: result.status,
      taskType: result.taskType,
      metrics,
      events,
      activation: agent.taskPoolActivation,
      answerHead: String(result.finalAnswer ?? "").slice(0, 300),
    },
    checks: {
      cliTaskPoolActive: cliActive,
      agentTaskPoolSubmit: events.submit >= 1,
      agentTaskStarts: events.start >= 2,
      dynamicPlanLlm: metrics.dynamicPlanLlm === 1,
      completed: result.status === "completed",
    },
  };

  report.ok = Object.values(report.checks).every(Boolean);
  writeFileSync(reportPath, JSON.stringify(report, null, 2), "utf8");
  writeFileSync(join(tmpdir(), "i7-strict-report.json"), JSON.stringify(report, null, 2), "utf8");
  console.log(JSON.stringify(report, null, 2));
  process.exit(report.ok ? 0 : 1);
};

main().catch((err) => {
  const report = { ok: false, error: err instanceof Error ? err.stack : String(err) };
  writeFileSync(reportPath, JSON.stringify(report, null, 2), "utf8");
  console.error(report);
  process.exit(1);
});
