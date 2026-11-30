import { type LlmClient, TaskType } from "@openintj/core";
import { describe, expect, it } from "vitest";
import { ControlPlane } from "../src/control-plane.js";
import {
  createDynamicPlan,
  measurePlanDepth,
  resolveDynamicPlanCaps,
  resolveDynamicPlanEnabled,
  validateDynamicPlanSteps,
} from "../src/dynamic-planner.js";
import { PlanGraph, buildPlanStep } from "../src/plan-graph.js";
import type { ParsedGoal } from "../src/types.js";

const goal = (rawInput: string): ParsedGoal => ({
  goalId: "g1",
  rawInput,
  taskType: TaskType.PLANNING,
  intent: "plan",
  entities: [],
  constraints: {},
  priority: 5,
  createdAt: Date.now() / 1000,
});

const stubLlm = (text: string): LlmClient => ({
  chat: async () => text,
  visionChat: async () => text,
  getStatus: () => ({
    provider: "mock",
    model: "mock",
    available: true,
    mode: "mock",
    status: "connected",
    visionSupported: false,
  }),
});

describe("P3-7 dynamic planner", () => {
  it("resolveDynamicPlanEnabled is opt-in", () => {
    expect(resolveDynamicPlanEnabled({})).toBe(false);
    expect(resolveDynamicPlanEnabled({ OPENINTJ_DYNAMIC_PLAN: "1" })).toBe(true);
  });

  it("caps clamp max nodes/depth", () => {
    const caps = resolveDynamicPlanCaps({
      OPENINTJ_DYNAMIC_PLAN_MAX_NODES: "99",
      OPENINTJ_DYNAMIC_PLAN_MAX_DEPTH: "99",
    });
    expect(caps.maxNodes).toBe(16);
    expect(caps.maxDepth).toBe(8);
  });

  it("rejects too many nodes, bad actions, cycles, and over-depth", () => {
    const caps = resolveDynamicPlanCaps({
      OPENINTJ_DYNAMIC_PLAN_MAX_NODES: "2",
      OPENINTJ_DYNAMIC_PLAN_MAX_DEPTH: "1",
    });
    expect(
      validateDynamicPlanSteps(
        {
          steps: [
            { stepId: "a", action: "analyze", description: "1" },
            { stepId: "b", action: "design", description: "2" },
            { stepId: "c", action: "implement", description: "3" },
          ],
        },
        caps,
      ).ok,
    ).toBe(false);

    expect(
      validateDynamicPlanSteps(
        { steps: [{ stepId: "a", action: "rm_rf", description: "nope" }] },
        resolveDynamicPlanCaps({}),
      ).ok,
    ).toBe(false);

    expect(
      validateDynamicPlanSteps(
        {
          steps: [
            { stepId: "a", action: "analyze", description: "1", dependencies: ["b"] },
            { stepId: "b", action: "design", description: "2", dependencies: ["a"] },
          ],
        },
        resolveDynamicPlanCaps({}),
      ).ok,
    ).toBe(false);

    const deep = validateDynamicPlanSteps(
      {
        steps: [
          { stepId: "a", action: "analyze", description: "1" },
          { stepId: "b", action: "design", description: "2", dependencies: ["a"] },
          { stepId: "c", action: "implement", description: "3", dependencies: ["b"] },
        ],
      },
      caps,
    );
    expect(deep.ok).toBe(false);
  });

  it("accepts bounded parallel DAG; steps stay pending (no fake completion)", () => {
    const caps = resolveDynamicPlanCaps({});
    const ok = validateDynamicPlanSteps(
      {
        steps: [
          { stepId: "s1", action: "search", description: "检索" },
          { stepId: "s2", action: "read_file", description: "读本地", params: { path: "a.md" } },
          {
            stepId: "s3",
            action: "respond",
            description: "汇总",
            dependencies: ["s1", "s2"],
          },
        ],
      },
      caps,
    );
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.steps.every((s) => s.status === "pending")).toBe(true);
      expect(measurePlanDepth(ok.steps)).toBe(1);
      const plan = new PlanGraph({ goal: goal("分析并汇总"), steps: ok.steps });
      expect(
        plan
          .getReadySteps()
          .map((s) => s.stepId)
          .sort(),
      ).toEqual(["s1", "s2"]);
    }
  });

  it("createDynamicPlan falls back on invalid LLM JSON", async () => {
    const template = new PlanGraph({
      goal: goal("x"),
      steps: [buildPlanStep({ stepId: "t1", action: "analyze", description: "template" })],
    });
    const out = await createDynamicPlan({
      goal: goal("规划一次发布"),
      llm: stubLlm("not json at all"),
      templateFallback: template,
    });
    expect(out.source).toBe("template_fallback");
    expect(out.plan.steps[0]?.stepId).toBe("t1");
  });

  it("createDynamicPlan accepts fenced JSON from LLM", async () => {
    const template = new PlanGraph({
      goal: goal("x"),
      steps: [buildPlanStep({ stepId: "t1", action: "analyze", description: "template" })],
    });
    const out = await createDynamicPlan({
      goal: goal("规划发布"),
      llm: stubLlm(`\`\`\`json
{"steps":[{"stepId":"a","action":"analyze","description":"拆目标"},{"stepId":"b","action":"verify","description":"验收","dependencies":["a"]}]}
\`\`\``),
      templateFallback: template,
    });
    expect(out.source).toBe("llm");
    expect(out.plan.steps).toHaveLength(2);
    expect(out.plan.steps.every((s) => s.status === "pending")).toBe(true);
  });

  it("ControlPlane.processInputDynamic respects force + opt-in", async () => {
    const cp = new ControlPlane();
    const off = await cp.processInputDynamic("做一个发布计划", TaskType.PLANNING, {
      llm: stubLlm('{"steps":[{"stepId":"a","action":"analyze","description":"x"}]}'),
    });
    expect(off.dynamic).toBeUndefined();

    const on = await cp.processInputDynamic("做一个发布计划", TaskType.PLANNING, {
      force: true,
      llm: stubLlm(
        '{"steps":[{"stepId":"a","action":"analyze","description":"拆"},{"stepId":"b","action":"respond","description":"答","dependencies":["a"]}]}',
      ),
    });
    expect(on.dynamic?.source).toBe("llm");
    expect(on.plan.steps.map((s) => s.stepId)).toEqual(["a", "b"]);
  });
});
