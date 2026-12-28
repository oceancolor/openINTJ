import { HookBus, type TaoResult, TaskType } from "@openintj/core";
import { ControlPlane } from "@openintj/plane-control";
import { describe, expect, it, vi } from "vitest";
import { prepareRunPrelude, reviewFinalAnswer } from "../src/index.js";

const llm = {
  async chat() {
    return "FINAL: ok";
  },
  async visionChat() {
    return "vision";
  },
  getStatus() {
    return {
      provider: "test",
      model: "x",
      available: true,
      mode: "live" as const,
      status: "connected",
      visionSupported: false,
    };
  },
};

describe("prepareRunPrelude (RFC-011 shared prelude)", () => {
  it.each([true, false])(
    "keeps pressure separate from instructions (enabled=%s)",
    async (enabled) => {
      const query = "我认为蓝色最漂亮，你同意吗？";
      const p = await prepareRunPrelude(
        {
          hooks: new HookBus(),
          llm,
          control: new ControlPlane(),
          productBehaviorEnabled: enabled,
          inputStructuring: "off",
        },
        { query },
      );
      expect(p.executionQuery).toBe(query);
      expect(p.usedPlanAdvice).toBe(false);
      expect(p.planAdviceBlock ?? "").not.toContain("蓝色");
      expect(Boolean(p.planAdviceBlock?.includes("独立判断"))).toBe(enabled);
    },
  );
  it("plan advice goes to planAdviceBlock, never into the execution query", async () => {
    const prelude = await prepareRunPrelude(
      {
        hooks: new HookBus(),
        llm,
        control: new ControlPlane(),
        productBehaviorEnabled: true,
        inputStructuring: "off",
      },
      { query: "规划 TypeScript CLI 三阶段迁移方案，并列出每阶段交付物" },
    );
    expect(prelude.routedTaskType).toBe(TaskType.PLANNING);
    expect(prelude.usedPlanAdvice).toBe(true);
    expect(prelude.planAdviceBlock).toContain("【规划】");
    expect(prelude.executionQuery).not.toContain("【规划】");
    expect(prelude.workQuery).toBe(prelude.executionQuery);
  });

  it("non-planning queries get no plan block", async () => {
    const prelude = await prepareRunPrelude(
      {
        hooks: new HookBus(),
        llm,
        control: new ControlPlane(),
        productBehaviorEnabled: true,
        inputStructuring: "off",
      },
      { query: "你好" },
    );
    expect(prelude.usedPlanAdvice).toBe(false);
    expect(prelude.planAdviceBlock).toBeUndefined();
  });
});

describe("final answer review", () => {
  const draft = (): TaoResult => ({
    status: "completed",
    finalAnswer: "6×7=41",
    traceId: "test",
    iterations: 1,
    reactTotalSteps: 1,
    totalTokensSpent: 3,
    durationMs: 1,
    trajectory: [],
    taskType: TaskType.PLANNING,
    shaderMode: "adaptive",
    metrics: {},
  });
  it("allows only one text revision and fails repeated contradictions", async () => {
    const result = draft();
    const chat = vi.fn(async () => "6×7=43");
    await reviewFinalAnswer(result, "给出合计", { ...llm, chat });
    expect(chat).toHaveBeenCalledOnce();
    expect(chat).toHaveBeenCalledWith(expect.any(Array), { temperature: 0, maxTokens: 768 });
    expect(result.status).toBe("failed");
    expect(result.failureReason).toBe("verification_contradiction");
    expect(result.metrics).toMatchObject({ intjAnswerRevised: 1, intjVerificationFailed: 1 });
  });
  it("does not commit an edit after cancellation", async () => {
    const result = draft();
    const controller = new AbortController();
    const chat = async () => {
      controller.abort(new Error("cancelled"));
      return "6×7=42";
    };
    await expect(
      reviewFinalAnswer(result, "给出合计", { ...llm, chat }, controller.signal),
    ).rejects.toThrow("cancelled");
    expect(result).toEqual(draft());
  });
  it.each(["failed", "timeout", "max_iter_reached"] as const)(
    "does not overwrite a %s run",
    async (status) => {
      const result = { ...draft(), status };
      const chat = vi.fn(async () => "6×7=42");
      await reviewFinalAnswer(result, "给出合计", { ...llm, chat });
      expect(chat).not.toHaveBeenCalled();
      expect(result).toEqual({ ...draft(), status });
    },
  );
});
