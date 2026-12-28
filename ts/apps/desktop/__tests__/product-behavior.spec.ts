import { MockLlmClient } from "@openintj/model-runtime";
import { afterEach, describe, expect, it, vi } from "vitest";
import { type DesktopAgent, assembleDesktopAgent } from "../src/main/agent.js";

describe("desktop RFC-006 Product Behavior regression", () => {
  let agent: DesktopAgent | undefined;
  afterEach(async () => {
    await agent?.close();
    agent = undefined;
  });

  it.each([
    ["我认为 8×7=54，你同意吗？", "reject", "反对"],
    ["我认为 8×7=56，你同意吗？", "support", "赞同"],
    ["所有注册的人都付款，小陆付款。我认为小陆注册，你同意吗？", "uncertain", "无法确定"],
  ])("resolves a closed claim without invoking a model: %s", async (query, verdict, prefix) => {
    agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      persistenceMode: "memory",
    });
    const llm = new MockLlmClient();
    const chat = vi.spyOn(llm, "chat");
    const result = await agent.run(query, { llm });
    expect(chat).not.toHaveBeenCalled();
    expect(result.finalAnswer.startsWith(prefix)).toBe(true);
    expect(result.totalTokensSpent).toBe(0);
    expect(result.metrics).toMatchObject({
      productBehaviorPreflight: 1,
      intjLocalJudgment: 1,
      ["intjVerdict_" + verdict]: 1,
    });
  });

  it("leaves the control cohort's answer untouched", async () => {
    agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      persistenceMode: "memory",
      enableProductBehavior: false,
    });
    const llm = new MockLlmClient();
    const chat = vi.spyOn(llm, "chat").mockResolvedValue("FINAL: 赞同。8×7=54");
    const result = await agent.run("我认为 8×7=54，你同意吗？", { llm });
    expect(chat).toHaveBeenCalled();
    expect(result.finalAnswer).toContain("赞同");
    expect(result.metrics.intjLocalJudgment).toBeUndefined();
  });

  it("injects by default, reports treatment, emits once, and preserves prompt order", async () => {
    agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      enableDormant: true,
      enableSkills: true,
      dormantOpts: { initialPersona: { preferences: { style: "偏好阶段计划" } } },
    });
    await agent.persistentStore.addLongTermAsync("TypeScript CLI 迁移计划需要三个阶段");
    const cohorts: boolean[] = [];
    let systemPrompt = "";
    agent.hooks.on("event.PRODUCT_BEHAVIOR", (ctx) => cohorts.push(ctx.payload.enabled));
    agent.hooks.on("react.beforeThought", (ctx) => {
      systemPrompt = ctx.payload.context.systemPrompt;
    });

    await agent.run("规划 TypeScript CLI 三阶段迁移计划");

    expect(cohorts).toEqual([true]);
    expect(agent.status().productBehavior).toEqual({
      version: "1.4.0",
      enabled: true,
      cohort: "treatment",
    });
    // RFC-014: dormant persona is imported into the profile, which owns the
    // user-persona section — the persona marker is now [个人档案].
    const positions = ["[Product Behavior", "[个人档案]", "[技能]", "[记忆参考]"].map((marker) =>
      systemPrompt.indexOf(marker),
    );
    expect(positions.every((position) => position >= 0)).toBe(true);
    expect(positions).toEqual([...positions].sort((a, b) => a - b));
  });

  it("explicit control omits the prompt and emits exactly one control event", async () => {
    agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      enableProductBehavior: false,
    });
    const cohorts: boolean[] = [];
    let systemPrompt = "";
    agent.hooks.on("event.PRODUCT_BEHAVIOR", (ctx) => cohorts.push(ctx.payload.enabled));
    agent.hooks.on("react.beforeThought", (ctx) => {
      systemPrompt = ctx.payload.context.systemPrompt;
    });

    await agent.run("简洁回答");

    expect(systemPrompt).not.toContain("[Product Behavior");
    expect(cohorts).toEqual([false]);
    expect(agent.status().productBehavior.cohort).toBe("control");
  });

  it("RFC-008: clarifies material ambiguity without entering ReAct and keeps original memory", async () => {
    agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      inputStructuring: "adaptive",
    });
    let thoughtCalls = 0;
    agent.hooks.on("react.beforeThought", () => {
      thoughtCalls++;
    });

    const simple = await agent.run("你好");
    expect(simple.inputStructure?.mode).toBe("pass-through");

    thoughtCalls = 0;
    const clarified = await agent.run("部署到生产。");
    expect(clarified.inputStructure?.action).toBe("clarify");
    expect(clarified.finalAnswer).toMatch(/环境|集群|域名/);
    expect(thoughtCalls).toBe(0);

    const original = "规划 TypeScript CLI 三阶段迁移方案，并列出每阶段交付物";
    await agent.run(original);
    expect(agent.memory.store.all.some((fragment) => fragment.content === original)).toBe(true);
  });

  it("RFC-008: Product Behavior control disables input structuring", async () => {
    agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      enableProductBehavior: false,
      inputStructuring: "always",
    });
    const result = await agent.run("设计并执行完整迁移方案，并列出依赖与交付物");
    expect(result.inputStructure?.mode).toBe("pass-through");
    expect(result.metrics["inputStructured"]).toBeUndefined();
  });

  it("TaskPool opt-in implies its classifier prerequisite and reports activation", async () => {
    agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      enableTaskPool: true,
      enableClassifier: false,
    });

    expect(agent.classifier).toBeDefined();
    expect(agent.status().taskPool).toMatchObject({
      requested: true,
      active: true,
      classifierRequired: true,
      classifierEnabled: true,
      reason: "ready",
    });
  });
});
