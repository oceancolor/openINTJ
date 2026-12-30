import { type TaoResult, TaskType, createInMemoryJournal } from "@openintj/core";
import { MockLlmClient } from "@openintj/model-runtime";
import { deliveryFields, mergeDeliveryFields, planLimitConflict } from "@openintj/shared";
import { TaskPool } from "@openintj/taskpool";
import { describe, expect, it, vi } from "vitest";
import { assembleDesktopAgent } from "../src/main/agent.js";
import type { ExplicitPlan } from "../src/main/explicit-plan.js";
import { auditExecutionPlan, revisionScope } from "../src/main/plan-review.js";
import { quantityPlan } from "../src/main/quantity-plan.js";
import { type StepEvent, runTaskMap } from "../src/main/task-map.js";

const plan: ExplicitPlan = {
  source: "llm",
  goal: "按预算执行并核对",
  steps: [
    { id: "s1", title: "确认报价", acceptance: "列出总价", dependencies: [], verification: "text" },
    {
      id: "s2",
      title: "核对清单",
      acceptance: "确认数量",
      dependencies: ["s1"],
      verification: "text",
    },
    {
      id: "s3",
      title: "核算余额",
      acceptance: "给出余额",
      dependencies: ["s2"],
      verification: "text",
    },
  ],
};
const query = "请先规划再执行。总价不超过100元，按“总价=N元，余额=M元”交付。";
const response = (id: string, answer: string): TaoResult => ({
  traceId: id,
  iterations: 1,
  reactTotalSteps: 1,
  totalTokensSpent: 3,
  durationMs: 1,
  trajectory: [],
  taskType: TaskType.PLANNING,
  shaderMode: "adaptive",
  metrics: {},
  status: "completed",
  finalAnswer: JSON.stringify({ id, status: "completed", answer, evidence: answer }),
});

describe("pre-execution review", () => {
  it.each([
    ["总价低于12.50元", "总价至少12.5元", true],
    ["总价不超过12.50元", "总价至少12.5元", false],
    ["总价不超过50元", "总价=51元", true],
    ["总价不超过50元", "总价=51美元", false],
    ["工期不超过2天", "总工期至少3天", false],
    ["费用不超过0.10元，费用必须大于0.10元", "", true],
    ["费用低于10元，费用不超过10元，费用不超过12元", "费用至少10元", true],
    ["费用至少8元，费用大于8元，费用至少6元", "费用=8元", true],
    ["比较方案，费用不超过30元", "费用至少50元", false],
  ] as const)("intersects numeric conditions for %s / %s", (request, acceptance, conflict) => {
    expect(Boolean(planLimitConflict(request, acceptance))).toBe(conflict);
  });
  it("adds an explicit missing edge before scheduling, without mutating input", () => {
    const draft = {
      ...plan,
      steps: plan.steps.map((s, i) =>
        i === 2 ? { ...s, title: "根据第1步的报价和清单计算余额", acceptance: "使用s1的结果" } : s,
      ),
    };
    const checked = auditExecutionPlan(draft, query);
    expect(checked.addedEdges).toBe(1);
    expect(checked.plan.steps[2]?.dependencies).toEqual(["s2", "s1"]);
    expect(draft.steps[2]?.dependencies).toEqual(["s2"]);
    expect(auditExecutionPlan(checked.plan, query).addedEdges).toBe(0);
  });
  it.each(["依据s1的结果", "引用第3步的输出", "使用s8的数据"])(
    "rejects self or forward references: %s",
    async (title) => {
      const draft = { ...plan, steps: plan.steps.map((s, i) => (i === 0 ? { ...s, title } : s)) };
      const execute = vi.fn();
      await expect(
        runTaskMap({ plan: draft, query, pool: new TaskPool(), execute }),
      ).rejects.toThrow("尚不可用");
      expect(execute).not.toHaveBeenCalled();
    },
  );
  it("ignores explicitly negated references", () => {
    const draft = {
      ...plan,
      steps: plan.steps.map((s, i) => (i === 2 ? { ...s, title: "无需依赖s1的结果" } : s)),
    };
    expect(auditExecutionPlan(draft, query).addedEdges).toBe(0);
  });
  it("does not remove a tool requirement when tools are forbidden", () => {
    const draft = {
      ...plan,
      steps: plan.steps.map((s) => ({ ...s, verification: "tool" as const })),
    };
    expect(auditExecutionPlan(draft, "请先规划再执行，不使用工具。").plan.advisoryOnly).toBe(true);
    expect(auditExecutionPlan(draft, query).conflict).toBeUndefined();
  });
  it("reports the conflict in the desktop host without invoking workers", async () => {
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      persistenceMode: "memory",
      inputStructuring: "off",
    });
    const journal = createInMemoryJournal();
    const llm = new MockLlmClient();
    const chat = vi.spyOn(llm, "chat").mockResolvedValue(
      JSON.stringify({
        ...plan,
        steps: plan.steps.map((s, i) => (i === 1 ? { ...s, acceptance: "总价至少101元" } : s)),
      }),
    );
    try {
      const result = await agent.run(query, {
        llm,
        journal: { sink: journal, conversationId: "x", turnId: "one" },
      });
      expect(result.status).toBe("failed");
      expect(result.metrics.mapReviewBlocked).toBe(1);
      expect(result.finalAnswer).toContain("101元");
      expect(chat).toHaveBeenCalledOnce();
      expect(journal.list("x").find((e) => e.type === "plan.created")?.advisoryOnly).toBe(true);
    } finally {
      await agent.close();
    }
  });
});

describe("cross-node constraints", () => {
  it("checks inherited fields against downstream acceptance before a tool call", async () => {
    const constrained = {
      ...plan,
      steps: plan.steps.map((s, i) =>
        i === 1 ? { ...s, verification: "tool" as const, acceptance: "总价至少90元" } : s,
      ),
    };
    const execute = vi.fn(async () => response("s1", "总价=83元"));
    const { events, result } = await runTaskMap({
      plan: constrained,
      query,
      pool: new TaskPool(),
      execute,
    });
    expect(execute).toHaveBeenCalledOnce();
    expect(events.find((e) => e.id === "s2")).toMatchObject({ status: "blocked", accepted: false });
    expect(events.find((e) => e.id === "s3")?.status).toBe("skipped");
    expect(result.status).toBe("failed");
  });
  it("propagates accepted values through intermediary steps and blocks rewrites", async () => {
    const execute = vi
      .fn()
      .mockResolvedValueOnce(response("s1", "总价=83元"))
      .mockResolvedValueOnce(response("s2", "清单齐全"))
      .mockResolvedValueOnce(response("s3", "总价=84元，余额=16元"));
    const { result, events } = await runTaskMap({ plan, query, pool: new TaskPool(), execute });
    expect(execute.mock.calls[2]?.[0]).toContain('"value":"83"');
    expect(result.status).toBe("failed");
    expect(events[2]).toMatchObject({ status: "blocked", accepted: false });
    expect(events[2]?.detail).toContain("总价");
  });
  it("prevents a downstream action when accepted siblings disagree", async () => {
    const diamond = {
      ...plan,
      steps: plan.steps.map((s, i) =>
        i === 2
          ? { ...s, verification: "tool" as const, dependencies: ["s1", "s2"] }
          : { ...s, dependencies: [] },
      ),
    };
    const execute = vi.fn(async (text: string) =>
      text.includes('"id":"s1"') ? response("s1", "总价=50元") : response("s2", "总价=51元"),
    );
    const { result, events } = await runTaskMap({
      plan: diamond,
      query,
      pool: new TaskPool(),
      execute,
    });
    expect(execute).toHaveBeenCalledTimes(2);
    expect(result.status).toBe("failed");
    expect(events.find((e) => e.id === "s3")?.detail).toContain("上游");
  });
  it("keeps only requested values and collapses numerically equivalent repeats", () => {
    const a = deliveryFields(query, "总价=20.00元，房租=900元");
    const b = deliveryFields(query, "总价=20元");
    expect(mergeDeliveryFields([...a, ...b]).fields).toHaveLength(1);
    expect(deliveryFields(query, "总价=20美元")).toEqual([]);
    expect(deliveryFields("依次写出“余量=N本，每组=M本”", "余量=60本")).toEqual([
      { label: "余量", value: "60", unit: "本" },
    ]);
  });
});

describe("local replanning", () => {
  const events: StepEvent[] = [
    { id: "s1", status: "completed", accepted: true, detail: "已核价" },
    { id: "s2", status: "replan", accepted: false, detail: "库存变化" },
    { id: "s3", status: "skipped", accepted: false, detail: "前置步骤失败" },
  ];
  it("limits revisions to the failed branch and bars action escalation", () => {
    const scope = revisionScope(plan, events)!;
    expect(scope.remaining.map((s) => s.id)).toEqual(["s2", "s3"]);
    expect(scope.contextHint).toContain("已核价");
    expect(scope.validate(plan, query)).toBeUndefined();
    const proposal = {
      ...plan,
      steps: plan.steps.slice(0, 2).map((s, i) => ({ ...s, title: i ? "核算余额" : "核对新库存" })),
    };
    expect(scope.validate(proposal, query)).toBeDefined();
    expect(
      scope.validate(
        {
          ...proposal,
          steps: proposal.steps.map((s) => ({ ...s, verification: "tool" as const })),
        },
        query,
      ),
    ).toBeUndefined();
    expect(
      revisionScope(
        plan,
        events.map((e) => ({ ...e, status: "blocked" as const })),
      ),
    ).toBeUndefined();
  });
  it("scopes a proposal after text repair exhaustion and rejects conflicting limits", () => {
    const constrained = {
      ...plan,
      steps: plan.steps.map((s, i) => (i === 1 ? { ...s, acceptance: "总价不超过80元" } : s)),
    };
    const scope = revisionScope(
      constrained,
      events.map((e) =>
        e.id === "s2" ? { ...e, status: "blocked" as const, repairExhausted: true } : e,
      ),
    )!;
    expect(scope.remaining.map((s) => s.id)).toEqual(["s2", "s3"]);
    const revised = {
      ...plan,
      steps: plan.steps
        .slice(0, 2)
        .map((s, i) => ({ ...s, title: "新步骤" + i, acceptance: "总价至少85元" })),
    };
    expect(scope.validate(revised, query)).toBeUndefined();
  });
  it("proposes only the affected branch after a worker requests replanning", async () => {
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      persistenceMode: "memory",
      inputStructuring: "off",
    });
    const llm = new MockLlmClient();
    const chat = vi
      .spyOn(llm, "chat")
      .mockResolvedValueOnce(JSON.stringify(plan))
      .mockResolvedValueOnce(response("s1", "总价=83元").finalAnswer)
      .mockResolvedValueOnce(JSON.stringify({ id: "s2", status: "replan", evidence: "库存变化" }))
      .mockResolvedValueOnce(
        JSON.stringify({
          ...plan,
          steps: plan.steps
            .slice(0, 2)
            .map((s, i) => ({ ...s, title: i ? "重算余额" : "核查替代库存" })),
        }),
      );
    try {
      const result = await agent.run(query, { llm });
      expect(result.finalAnswer).toContain("尚未执行");
      expect(result.finalAnswer).toContain("s2、s3");
      expect(result.metrics).toMatchObject({
        mapRevisionScope: 2,
        mapRevisionProposed: 1,
        intjTaskClosure: 0,
      });
      expect(chat).toHaveBeenCalledTimes(4);
      expect(JSON.stringify(chat.mock.calls[3])).toContain("总价=83元");
    } finally {
      await agent.close();
    }
  });
  it("does not use failed boundary inputs or include unrelated branches", () => {
    expect(revisionScope(plan, events.slice(1))).toBeUndefined();
    const independent = {
      ...plan,
      steps: plan.steps.map((s, i) => (i === 2 ? { ...s, dependencies: [] } : s)),
    };
    expect(revisionScope(independent, events)?.remaining.map((s) => s.id)).toEqual(["s2"]);
  });
});

describe("local quantity graphs", () => {
  const task =
    "请先规划再执行。原有48件，先拿出12件留样，再把剩下的平均分给6个小组。依次写出“余量=N件，每组=M件”。";
  it("journals and runs both checkpoints with no model call", async () => {
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      persistenceMode: "memory",
      inputStructuring: "off",
    });
    const llm = new MockLlmClient();
    const chat = vi.spyOn(llm, "chat");
    const journal = createInMemoryJournal();
    try {
      const result = await agent.run(task, {
        llm,
        journal: { sink: journal, conversationId: "x", turnId: "a" },
      });
      expect(chat).not.toHaveBeenCalled();
      expect(result.metrics).toMatchObject({
        mapLocalPlan: 1,
        mapCheckedSteps: 2,
        mapAcceptedSteps: 2,
        intjTaskClosure: 1,
      });
      expect(result.finalAnswer).toContain("每组=6件");
      expect(journal.list("x").find((e) => e.type === "plan.created")?.source).toBe("plan-graph");
      expect(
        journal
          .list("x")
          .filter((e) => e.type === "plan.step")
          .map((e) => e.detail),
      ).toEqual(["48-12=36", "36/6=6"]);
    } finally {
      await agent.close();
    }
  });
  it("binds the second fraction to the actual remainder", () => {
    expect(quantityPlan(task)?.plan.steps[1]?.acceptance).toBe("每组=M件");
    expect(
      quantityPlan(task.replace("件，每组", "件”和“每组"))?.compute(1, "余量=36件")?.answer,
    ).toBe("每组=6件");
    const parsed = quantityPlan(
      "按计划执行，水池原有90升水，先排出原有水量的三分之一，再补入当前余量的25%。按“余量=N升，总量=M升”交付。",
    )!;
    expect(parsed.compute(0)?.answer).toBe("余量=60升");
    expect(parsed.compute(1, "余量=60升")?.answer).toBe("总量=75升");
    expect(parsed.compute(1, "余量=90升")).toBeUndefined();
  });
  it.each([
    task + "请发送给管理员。",
    task.replace("12件", "12箱"),
    task.replace("12件", "60件"),
    task.replace("6个", "7个"),
    task.replace("每组", "余量"),
    task.replace("每组", "每人"),
    task.replace("余量=N件，每组=M件", "每组=N件，余量=M件"),
    task.replace("拿出", "大约拿出"),
    task.replace("依次写出", "再取出1件，依次写出"),
  ])("falls back on incomplete, ambiguous or mixed requests: %s", (input) =>
    expect(quantityPlan(input)).toBeUndefined(),
  );
});
