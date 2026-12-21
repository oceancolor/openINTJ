import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, readdirSync, realpathSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { type LlmClient, createInMemoryJournal } from "@openintj/core";
import { PRODUCT_BEHAVIOR_VERSION } from "@openintj/shared";
import { expect, it, vi } from "vitest";
import { assembleDesktopAgent } from "../src/main/agent.js";
import { INTJ_AB_CASES } from "./intj-ab-cases.js";
import type { IntjAbCall, IntjAbRow, IntjAbRun } from "./intj-ab-report.js";

// Copy this spec and the frozen fixture verbatim to the reference checkout.
// All scoring runs offline on the candidate, never in the reference process.
const hash = (file: string) =>
  createHash("sha256")
    .update(readFileSync(new URL(file, import.meta.url)))
    .digest("hex");

function verifyCheckout() {
  expect(PRODUCT_BEHAVIOR_VERSION).toBe(process.env.INTJ_AB_EXPECT_VERSION);
  const packages = realpathSync(fileURLToPath(new URL("../../../packages/", import.meta.url)));
  const require = createRequire(import.meta.url);
  for (const name of ["core", "shared", "runtime", "model-runtime", "plane-memory", "taskpool"]) {
    const entry = realpathSync(require.resolve(`@openintj/${name}`));
    if (!entry.startsWith(packages + sep))
      throw new Error(`Foreign workspace dependency: ${entry}`);
  }
  expect(process.env.OPENINTJ_E2E_APPROVAL_SMOKE).not.toBe("1");
}

function measuredClient(url: string, config: IntjAbRun["config"]) {
  const calls: IntjAbCall[] = [];
  const errors: unknown[] = [];
  const client: LlmClient = {
    getStatus: () => ({
      provider: "llama.cpp",
      model: config.model,
      available: true,
      mode: "live",
      status: "connected",
      visionSupported: false,
    }),
    async visionChat() {
      const error = new Error("Unexpected vision request");
      errors.push(error);
      throw error;
    },
    async chat(messages, options) {
      try {
        const system = messages.find((message) => message.role === "system")?.content;
        const phase = String(system).includes("任务规划器")
          ? "plan"
          : String(system).includes("最终答案编辑器")
            ? "revision"
            : "answer";
        const timeout = AbortSignal.timeout(90_000);
        const response = await fetch(url, {
          method: "POST",
          redirect: "error",
          headers: { "Content-Type": "application/json" },
          signal: options?.signal ? AbortSignal.any([timeout, options.signal]) : timeout,
          body: JSON.stringify({
            messages: messages.map(({ role, content }) => ({ role, content })),
            model: config.model,
            temperature: config.temperature,
            seed: config.seed,
            max_tokens: Math.min(options?.maxTokens ?? config.maxTokens, config.maxTokens),
            cache_prompt: false,
            stream: false,
          }),
        });
        if (!response.ok) throw new Error(`Inference HTTP ${response.status}`);
        const { choices, usage, model } = await response.json();
        const choice = choices?.[0];
        const promptTokens = usage?.prompt_tokens;
        const completionTokens = usage?.completion_tokens;
        if (
          model !== config.model ||
          typeof choice?.message?.content !== "string" ||
          !["stop", "length"].includes(choice.finish_reason) ||
          !Number.isSafeInteger(promptTokens) ||
          promptTokens < 1 ||
          !Number.isSafeInteger(completionTokens) ||
          completionTokens < 0 ||
          usage.total_tokens !== promptTokens + completionTokens
        )
          throw new Error("Unverified model, answer or token usage");
        calls.push({ phase, promptTokens, completionTokens, finish: choice.finish_reason });
        return choice.message.content;
      } catch (error) {
        // Planner and editor deliberately recover from some failures. An incomplete
        // provider ledger must still invalidate the entire measurement.
        errors.push(error);
        throw error;
      }
    },
  };
  return { client, calls, errors };
}

async function trial(
  item: (typeof INTJ_AB_CASES)[number],
  config: IntjAbRun["config"],
  url: string,
  workspaceDir: string,
): Promise<IntjAbRow> {
  const agent = await assembleDesktopAgent({
    workspaceDir,
    llmProvider: "mock",
    embedProvider: "simple",
    persistenceMode: "memory",
    enableProductBehavior: true,
    inputStructuring: "off",
    enableClassifier: false,
    enableTaskPool: false,
    enableSkills: false,
    enableSkillLearning: false,
    enableDormant: false,
    enablePersona: false,
    enableProfile: false,
    enableCommands: false,
    enableScheduler: false,
    enableConnectors: false,
    enableSubagents: false,
    enableCompaction: false,
    enableOtel: false,
    selfConsistency: { samples: 1 },
    maxTaoIterations: 1,
  });
  const { client, calls, errors } = measuredClient(url, config);
  const journal = createInMemoryJournal();
  const unexpected = new Error("Unexpected bootstrap inference");
  const chat = vi.spyOn(agent.llm, "chat").mockRejectedValue(unexpected);
  const vision = vi.spyOn(agent.llm, "visionChat").mockRejectedValue(unexpected);
  try {
    for (const tool of agent.toolHub.list()) agent.toolHub.unregister(tool.name);
    expect(agent.toolHub.list()).toHaveLength(0);
    const result = await agent.run(item.query, {
      llm: client,
      journal: { sink: journal, conversationId: "ab", turnId: item.id },
    });
    expect(chat).not.toHaveBeenCalled();
    expect(vision).not.toHaveBeenCalled();
    if (errors.length) throw errors[0];
    if (!calls.length && !result.metrics.productBehaviorPreflight)
      throw new Error(`No live inference or deterministic preflight for ${item.id}`);
    const records = journal.list("ab");
    const plan = records.find((entry) => entry.type === "plan.created");
    const events = records.flatMap((entry) =>
      entry.type === "plan.step"
        ? [{ id: entry.stepId, status: entry.status, accepted: entry.accepted }]
        : [],
    );
    return {
      id: item.id,
      status: result.status,
      finalAnswer: result.finalAnswer,
      calls,
      ...(plan?.type === "plan.created" && {
        steps: plan.steps.map(({ id, dependencies }) => ({ id, dependencies })),
      }),
      ...(result.metrics.taskMap || events.length ? { events } : {}),
      mapInvalid: result.metrics.mapInvalid === 1,
    };
  } finally {
    chat.mockRestore();
    vision.mockRestore();
    await agent.close();
  }
}

it.runIf(process.env.RUN_INTJ_AB === "1")(
  "measures the desktop host against a loopback llama.cpp model",
  async () => {
    verifyCheckout();
    const model = process.env.INTJ_AB_MODEL;
    const output = process.env.INTJ_AB_OUTPUT;
    if (!model || !output) throw new Error("Expected INTJ_AB_MODEL and INTJ_AB_OUTPUT");
    const port = Number(process.env.INTJ_AB_PORT ?? 18937);
    if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("Invalid port");
    const url = `http://127.0.0.1:${port}/v1/chat/completions`;
    const config = {
      model,
      fixtureHash: hash("./intj-ab-cases.ts"),
      harnessHash: hash("./intj-ab.live.spec.ts"),
      seed: 42,
      temperature: 0,
      maxTokens: 1024,
    };
    const workspace = join(dirname(resolve(output)), "empty-workspace");
    mkdirSync(workspace, { recursive: true });
    const run: IntjAbRun = { version: PRODUCT_BEHAVIOR_VERSION, config, rows: [] };
    for (const item of INTJ_AB_CASES) {
      expect(readdirSync(workspace)).toHaveLength(0);
      const row = await trial(item, config, url, workspace);
      run.rows.push(row);
      console.info(run.version, item.id, row.status, row.calls.length);
    }
    expect(run.rows.some((row) => row.calls.length > 0)).toBe(true);
    writeFileSync(output, JSON.stringify(run, null, 2), { flag: "wx" });
  },
  600_000,
);
