import { fileURLToPath } from "node:url";
import {
  type TaoResult,
  TaskType,
  createInMemoryJournal,
  deriveHistory,
  estimateTokens,
} from "@openintj/core";
import { MockLlmClient } from "@openintj/model-runtime";
import { evaluateIntjRun } from "@openintj/shared";
import { TaskPool } from "@openintj/taskpool";
import { describe, expect, it, vi } from "vitest";
import { assembleDesktopAgent } from "../src/main/agent.js";
import { parseExplicitPlan } from "../src/main/explicit-plan.js";
import { bindStepQuantity } from "../src/main/step-quantity.js";
import { requestsStepExecution, respectStepOrder, runTaskMap } from "../src/main/task-map.js";

const query = "请先规划再执行，核算本季度预算并给出方案。";
const original = {
  goal: "选出可负担的投放方案",
  judgment: {
    stance: "challenge",
    facts: ["本季度预算三万元"],
    assumptions: ["新渠道转化率不会下降"],
    objections: ["全量投放会超预算"],
    alternatives: ["先小额试投"],
  },
  steps: [
    {
      title: "核算单价",
      acceptance: "列出每次投放单价",
      dependencies: [],
      blockedIf: "合同缺失",
      replanIf: "价格翻倍",
      verification: "text",
    },
    {
      title: "确定投放量",
      acceptance: "总价不超过三万元",
      dependencies: [1],
      verification: "text",
    },
  ],
};
const plan = parseExplicitPlan(JSON.stringify(original))!;
const receipt = (id: string, answer: string, status = "completed") =>
  JSON.stringify({ id, status, evidence: answer, answer });
const output = (answer: string): TaoResult => ({
  status: "completed",
  finalAnswer: answer,
  traceId: "trace",
  iterations: 1,
  reactTotalSteps: 1,
  totalTokensSpent: 3,
  durationMs: 1,
  trajectory: [],
  taskType: TaskType.PLANNING,
  shaderMode: "adaptive",
  metrics: {},
});

describe("task map through the desktop host", () => {
  const fixture = async (pool = false) => {
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      persistenceMode: "memory",
      workspaceDir: fileURLToPath(new URL("../", import.meta.url)),
      enableTaskPool: pool,
      inputStructuring: "off",
    });
    const journal = createInMemoryJournal();
    const llm = new MockLlmClient();
    const chat = vi.spyOn(llm, "chat").mockResolvedValueOnce(JSON.stringify(original));
    const run = (text = query) =>
      agent.run(text, { llm, journal: { sink: journal, conversationId: "test", turnId: "t" } });
    return { agent, chat, journal, run };
  };
  it.each([true, false])("executes the displayed DAG once, even with TaskPool=%s", async (pool) => {
    const { agent, chat, journal, run } = await fixture(pool);
    const otherPlanner = vi.spyOn(agent.control, "processInputDynamic");
    try {
      chat
        .mockResolvedValueOnce("FINAL: " + receipt("s1", "每次投放 500 元"))
        .mockResolvedValueOnce("FINAL: " + receipt("s2", "最多 60 次"));
      const result = await run();
      expect(otherPlanner).not.toHaveBeenCalled();
      expect(chat).toHaveBeenCalledTimes(3);
      expect(result.status).toBe("completed");
      const first = JSON.stringify(chat.mock.calls[1]?.[0]);
      expect(first).toContain("全量投放会超预算");
      expect(first).toContain("合同缺失");
      expect(first).toContain("价格翻倍");
      expect(first).not.toContain("确定投放量");
      const textRequest = chat.mock.calls[1]?.[0].at(-1)?.content;
      expect(textRequest).toContain("只输出一个 JSON 对象");
      expect(textRequest).not.toContain("FINAL:");
      expect(textRequest).not.toContain("completed|blocked|replan");
      expect(JSON.stringify(chat.mock.calls[2]?.[0])).toContain("每次投放 500 元");
      expect(result.finalAnswer).toContain("最多 60 次");
      expect(result.finalAnswer).not.toContain("evidence");
      expect(result.metrics).toMatchObject({
        taskMap: 1,
        mapAcceptedSteps: 2,
        intjPlanAdherence: 1,
        intjTaskClosure: 1,
      });
      const entries = journal.list("test");
      const created = entries.find((e) => e.type === "plan.created")!;
      expect(created.judgment).toEqual(original.judgment);
      expect(created.steps[1]?.dependencies).toEqual(["s1"]);
      const events = entries.filter((e) => e.type === "plan.step");
      expect(events.map((e) => e.stepId)).toEqual(["s1", "s2"]);
      const scored = evaluateIntjRun({
        finalAnswer: result.finalAnswer,
        expectedAssumptions: ["新渠道转化率不会下降", "部门已批准预算"],
        assumptions: created.judgment!.assumptions,
        steps: created.steps,
        events: events.map(({ stepId, status, accepted }) => ({ id: stepId, status, accepted })),
      });
      expect(scored.assumptionRecall.rate).toBe(0.5);
      expect(scored.planAdherence.rate).toBe(1);
      expect(deriveHistory(entries).map((m) => m.content)).toEqual([query, result.finalAnswer]);
    } finally {
      await agent.close();
    }
  });

  it("verifies a real read_file observation before sending its result to the next step", async () => {
    const { agent, chat, run } = await fixture();
    try {
      chat
        .mockReset()
        .mockResolvedValueOnce(
          JSON.stringify({
            goal: "确认包名",
            steps: [
              {
                title: "读取 package.json",
                acceptance: "找到包名",
                verification: "tool",
                dependencies: [],
              },
              {
                title: "归纳包名",
                acceptance: "写出包名",
                verification: "text",
                dependencies: [1],
              },
            ],
          }),
        )
        .mockResolvedValueOnce(
          'Thought: read\nAction: read_file\nAction-Input: {"path":"package.json"}',
        )
        .mockResolvedValueOnce(
          'FINAL: {"id":"s1","status":"completed","usedTool":"read_file","evidence":"@openintj/desktop","answer":"包名 @openintj/desktop"}',
        )
        .mockResolvedValueOnce("FINAL: " + receipt("s2", "包名为 @openintj/desktop"));
      const result = await run("请先规划再执行，读取 package.json 并归纳包名");
      expect(result.finalAnswer).toContain("包名为 @openintj/desktop");
      expect(result.status).toBe("completed");
      expect(
        result.trajectory.some(
          ({ state }) =>
            state.type === "observation" &&
            state.toolResult.toolName === "read_file" &&
            state.toolResult.success,
        ),
      ).toBe(true);
    } finally {
      await agent.close();
    }
  });

  it("never retries a blocked branch as an unrestricted whole-task answer", async () => {
    const { agent, chat, journal, run } = await fixture(true);
    try {
      chat.mockResolvedValueOnce("FINAL: " + receipt("s1", "合同缺失", "blocked"));
      const result = await run();
      expect(result.status).toBe("failed");
      expect(result.finalAnswer).toContain("合同缺失");
      expect(result.metrics).toMatchObject({
        intjPlanAdherence: 0,
        intjTaskClosure: 0,
        mapBlocked: 1,
      });
      expect(chat).toHaveBeenCalledTimes(2);
      expect(
        journal
          .list("test")
          .filter((e) => e.type === "plan.step")
          .map((e) => e.status),
      ).toEqual(["blocked", "skipped"]);
    } finally {
      await agent.close();
    }
  });

  it("edits an incomplete text receipt once, journals only its final outcome and releases its dependent", async () => {
    const { agent, chat, journal, run } = await fixture(true);
    try {
      chat
        .mockResolvedValueOnce(
          JSON.stringify({ id: "s1", status: "completed", evidence: "单价500元" }),
        )
        .mockResolvedValueOnce(receipt("s1", "每次投放500元"))
        .mockResolvedValueOnce(receipt("s2", "最多60次"));
      const result = await run();
      expect(result.status).toBe("completed");
      expect(chat).toHaveBeenCalledTimes(4);
      const [messages, options] = chat.mock.calls[2]!;
      expect(messages.map((message) => message.role)).toEqual(["system", "user"]);
      expect(messages[0]?.content).toContain("节点回执编辑器");
      expect(messages[1]?.content).toContain("单价500元");
      expect(options).toMatchObject({ temperature: 0, maxTokens: 384 });
      expect(options?.tools).toBeUndefined();
      expect(JSON.stringify(chat.mock.calls[3]?.[0])).toContain("每次投放500元");
      expect(result.metrics).toMatchObject({
        mapRepairAttempts: 1,
        mapRepairSucceeded: 1,
        mapRepairFailed: 0,
        intjTaskClosure: 1,
      });
      const events = journal.list("test").filter((event) => event.type === "plan.step");
      expect(events.map((event) => event.stepId)).toEqual(["s1", "s2"]);
      expect(events[0]).toMatchObject({
        accepted: true,
        repair: { method: "model", reason: "receipt" },
      });
      expect(events[1]?.repair).toBeUndefined();
      expect(deriveHistory(journal.list("test")).map((message) => message.content)).toEqual([
        query,
        result.finalAnswer,
      ]);
    } finally {
      await agent.close();
    }
  });

  it("enforces the user's sequence in both the displayed map and the scheduler", async () => {
    const { agent, chat, journal, run } = await fixture(true);
    try {
      chat
        .mockReset()
        .mockResolvedValueOnce(
          JSON.stringify({
            ...original,
            steps: original.steps.map((step) => ({ ...step, dependencies: [] })),
          }),
        )
        .mockResolvedValueOnce(receipt("s1", "合同缺失", "blocked"));
      const result = await run("请先规划再执行。先核算报价，再决定投放量。");
      expect(result.status).toBe("failed");
      expect(chat).toHaveBeenCalledTimes(2);
      const records = journal.list("test");
      const created = records.find((event) => event.type === "plan.created");
      expect(created?.steps[1]?.dependencies).toEqual(["s1"]);
      expect(
        records.filter((event) => event.type === "plan.step").map((event) => event.status),
      ).toEqual(["blocked", "skipped"]);
    } finally {
      await agent.close();
    }
  });

  it("keeps parallel branches and never promotes an invalid graph", () => {
    const independent = { ...plan, steps: plan.steps.map((s) => ({ ...s, dependencies: [] })) };
    expect(respectStepOrder(independent, query)).toBe(independent);
    expect(respectStepOrder(independent, "先并行调查渠道，再合并")).toBe(independent);
    expect(respectStepOrder(independent, "Execute step by step").steps[1]?.dependencies).toEqual([
      "s1",
    ]);
    expect(independent.steps[1]?.dependencies).toEqual([]);
    const invalid = { ...independent, advisoryOnly: true as const };
    expect(respectStepOrder(invalid, "依次执行")).toBe(invalid);
  });

  it("stops the old map, proposes one revision and does not replay actions", async () => {
    const { agent, chat, run } = await fixture();
    try {
      chat
        .mockResolvedValueOnce("FINAL: " + receipt("s1", "价格翻倍", "replan"))
        .mockResolvedValueOnce(
          JSON.stringify({
            ...original,
            steps: [{ ...original.steps[0], title: "重新询价" }, original.steps[1]],
          }),
        );
      const result = await run();
      expect(chat).toHaveBeenCalledTimes(3);
      expect(JSON.stringify(chat.mock.calls[2]?.[0])).toContain("价格翻倍");
      expect(result.status).toBe("failed");
      expect(result.metrics).toMatchObject({
        mapReplan: 1,
        mapRevisionProposed: 1,
        intjTaskClosure: 0,
      });
      expect(result.finalAnswer).toContain("重新询价");
      expect(result.finalAnswer).toContain("尚未执行");
    } finally {
      await agent.close();
    }
  });

  it("does not schedule an invalid graph or remove its bad dependency", async () => {
    const { agent, chat, run } = await fixture();
    try {
      chat.mockReset().mockResolvedValueOnce(
        JSON.stringify({
          ...original,
          steps: [{ ...original.steps[0], dependencies: [2] }, original.steps[1]],
        }),
      );
      const result = await run();
      expect(result.metrics.mapInvalid).toBe(1);
      expect(result.status).toBe("failed");
      expect(chat).toHaveBeenCalledTimes(1);
    } finally {
      await agent.close();
    }
  });
  it("keeps planning-only requests out of the executor", async () => {
    const { agent, chat, run } = await fixture(true);
    try {
      chat.mockResolvedValue("FINAL: 1. 核算单价。2. 确定投放量。");
      const result = await run("请规划投放步骤，只给方案，不要执行。");
      expect(result.metrics.taskMap).toBeUndefined();
      expect(result.metrics.intjPlanAdherence).toBeUndefined();
      expect(requestsStepExecution("只要计划，不要分步执行")).toBe(false);
    } finally {
      await agent.close();
    }
  });
  it.each([
    "不要按计划执行，只输出风险清单",
    "不要逐步执行",
    "Don't execute the plan",
    "如何按计划执行这个任务？",
    "请只给我一份方案，分步执行留到下周",
  ])("does not infer authority from %s", (text) => {
    expect(requestsStepExecution(text)).toBe(false);
  });
});

describe("node acceptance checks", () => {
  const calculationPlan = {
    ...plan,
    steps: plan.steps.map((step, index) => ({
      ...step,
      title: index ? "计算组数" : "计算余量",
      acceptance: index ? "给出组数" : "给出扣除后的余量",
    })),
  };
  const calculationQuery = "请先规划再执行。原有30份，先计算扣除6份的余量，再计算每组4份有几组。";
  const calculated = (id: string, evidence: string, answer: string) =>
    output(JSON.stringify({ id, evidence, answer, status: "completed" }));

  it.each(["30-6=24", "30-6=23"])(
    "recomputes %s into the matching requested field without a model call",
    async (evidence) => {
      const chat = vi.fn(async () => "unexpected");
      const execute = vi
        .fn()
        .mockResolvedValueOnce(calculated("s1", evidence, "共6组"))
        .mockResolvedValueOnce(calculated("s2", "24/4=6", "组数=6组"));
      const { result, events } = await runTaskMap({
        plan: calculationPlan,
        query: calculationQuery + "按“余量=N份，组数=M组”交付。",
        pool: new TaskPool(),
        execute,
        repairClient: { chat },
      });
      expect(result.status).toBe("completed");
      expect(chat).not.toHaveBeenCalled();
      expect(execute).toHaveBeenCalledTimes(2);
      expect(execute.mock.calls[1]?.[0]).toContain("余量=24份");
      expect(execute.mock.calls[1]?.[0]).not.toContain("共6组");
      expect(events[0]).toMatchObject({
        detail: "30-6=24",
        repair: { method: "local", reason: "calculation" },
      });
      expect(result.metrics).toMatchObject({
        mapRepairAttempts: 1,
        mapRepairLocal: 1,
        mapRepairTokens: 0,
        mapRepairSucceeded: 1,
        mapCheckedSteps: 2,
      });
      expect(result.totalTokensSpent).toBe(6);
    },
  );

  it("derives a count from a verified upstream quantity instead of reusing the first formula", async () => {
    const chat = vi.fn(async () => "unexpected");
    const execute = vi
      .fn()
      .mockResolvedValueOnce(calculated("s1", "30-6=24", "余量=24份"))
      .mockResolvedValueOnce(calculated("s2", "30-6=24", "组数=24组"));
    const { result, events } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery + "按“余量=N份，组数=M组”交付。",
      pool: new TaskPool(),
      execute,
      repairClient: { chat },
    });
    expect(chat).not.toHaveBeenCalled();
    expect(result.status).toBe("completed");
    expect(result.finalAnswer).toContain("组数=6组");
    expect(events[1]).toMatchObject({
      detail: "24/4=6",
      repair: { method: "local", reason: "calculation" },
    });
    expect(result.metrics.mapRepairLocal).toBe(1);
  });

  it.each([
    ["每袋装5件", "库存23件", true],
    ["每袋装5件", "库存25个", true],
    ["每袋装5件", "库存25件", false],
    ["每袋装5件，每箱装10件", "库存25件", true],
    ["每袋最多装5件", "库存25件", true],
  ] as const)(
    "does not derive an exact count from ambiguous capacity or unverified quantities: %s %s %s",
    (rate, result, checked) => {
      const bound = bindStepQuantity({
        query: rate + "，按“合计=N袋”交付",
        title: "计算袋数",
        acceptance: "共几袋",
        calculation: true,
        upstream: [{ result, checked }],
      });
      expect(bound?.expected).toBeUndefined();
    },
  );

  it("keeps a failed edit isolated from independent branches", async () => {
    const independent = {
      ...plan,
      steps: plan.steps.map((step) => ({ ...step, dependencies: [] })),
    };
    const execute = vi.fn(async (text: string) =>
      text.includes('"id":"s1"')
        ? output(receipt("s1", "<交付物>"))
        : output(receipt("s2", "独立分支交付")),
    );
    const chat = vi.fn(async () => "not a receipt");
    const { events, result } = await runTaskMap({
      plan: independent,
      query,
      pool: new TaskPool({ maxConcurrency: 2 }),
      execute,
      repairClient: { chat },
    });
    expect(execute).toHaveBeenCalledTimes(2);
    expect(chat).toHaveBeenCalledOnce();
    expect(events.find((e) => e.id === "s2")).toMatchObject({
      status: "completed",
      accepted: true,
    });
    expect(result.finalAnswer).toContain("独立分支交付");
    expect(result.metrics).toMatchObject({ mapRepairFailed: 1, mapAcceptedSteps: 1 });
  });

  it("preserves the value when repairing a label without treating formatting as proof", async () => {
    const execute = vi
      .fn()
      .mockResolvedValueOnce(calculated("s1", "清点报名记录", "报名人数为23人"))
      .mockResolvedValueOnce(output(receipt("s2", "报名=23人")));
    const { result } = await runTaskMap({
      plan: {
        ...plan,
        steps: plan.steps.map((step, i) => (i ? step : { ...step, title: "计算报名人数" })),
      },
      query: "请先规划再执行。按“报名=N人”输出。",
      pool: new TaskPool(),
      execute,
    });
    expect(execute.mock.calls[1]?.[0]).toContain("报名=23人");
    expect(result.status).toBe("failed");
    expect(result.failureReason).toBe("delivery_unverified");
    expect(result.finalAnswer).not.toContain("23人");
    expect(result.metrics).toMatchObject({
      mapExecutionComplete: 1,
      mapDeliveryVerified: 0,
      mapDeliveryUnverified: 1,
      mapRepairSucceeded: 1,
      mapRepairLocal: 1,
      mapCheckedSteps: 0,
    });
  });

  it.each([
    ["余量=N份，组数=M组", "29-5=24", "余量=25份"],
    ["余量=N份，组数=M组", "30-6=24", "余量=25吨"],
    ["余量=N份，余量=M吨", "30-6=24", "余量=25份"],
  ])("does not guess a unit or use invented operands for %s", async (format, evidence, answer) => {
    const execute = vi.fn(async () => calculated("s1", evidence, answer));
    const { events, result } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery + "按“" + format + "”输出。",
      pool: new TaskPool(),
      execute,
    });
    expect(execute).toHaveBeenCalledOnce();
    expect(events.map((e) => e.status)).toEqual(["blocked", "skipped"]);
    expect(result.metrics.mapRepairLocal).toBe(0);
  });

  it.each([
    ["failed worker", { ...output(receipt("s1", "故障")), status: "failed" as const }],
    ["invalid JSON", output("not an acknowledgment")],
    ["wrong node", output(receipt("s2", "错位"))],
    ["blocked", output(receipt("s1", "缺少前提", "blocked"))],
    ["replan", output(receipt("s1", "条件变化", "replan"))],
    [
      "unauthorized tool claim",
      output(
        JSON.stringify({
          id: "s1",
          status: "completed",
          usedTool: "read_file",
          evidence: "",
          answer: "",
        }),
      ),
    ],
  ] as const)("never turns %s into a model edit", async (_, response) => {
    const chat = vi.fn(async () => receipt("s1", "不应调用"));
    const execute = vi.fn(async () => response);
    const { result } = await runTaskMap({
      plan,
      query,
      pool: new TaskPool(),
      execute,
      repairClient: { chat },
    });
    expect(chat).not.toHaveBeenCalled();
    expect(execute).toHaveBeenCalledOnce();
    expect(result.metrics.mapRepairAttempts).toBe(0);
    expect(result.status).toBe("failed");
  });

  it("does not replay a tool even with TaskPool retries enabled", async () => {
    const chat = vi.fn(async () => receipt("s1", "不应调用"));
    const execute = vi.fn(async () => output("invalid tool receipt"));
    const { result } = await runTaskMap({
      plan: {
        ...plan,
        steps: plan.steps.map((step) => ({ ...step, verification: "tool" as const })),
      },
      query,
      pool: new TaskPool({ retry: { maxRetries: 2, initialBackoffMs: 0 } }),
      execute,
      repairClient: { chat },
    });
    expect(execute).toHaveBeenCalledOnce();
    expect(chat).not.toHaveBeenCalled();
    expect(result.status).toBe("failed");
  });

  it("uses accepted inputs for one isolated repair, charges it and never replays a predecessor", async () => {
    const fixed = calculated("s2", "24/4=6", "共6组").finalAnswer;
    const chat = vi.fn(async () => fixed);
    const execute = vi
      .fn()
      .mockResolvedValueOnce(calculated("s1", "30-6=24", "余量24份"))
      .mockResolvedValueOnce(calculated("s2", "24/4=7", "共7组"));
    const { result, events } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery,
      pool: new TaskPool(),
      execute,
      repairClient: { chat },
    });
    expect(chat).toHaveBeenCalledOnce();
    expect(JSON.stringify(chat.mock.calls[0])).toContain("余量24份");
    expect(execute).toHaveBeenCalledTimes(2);
    expect(result.totalTokensSpent).toBe(6 + estimateTokens(fixed));
    expect(result.metrics).toMatchObject({
      mapRepairSucceeded: 1,
      mapRepairLocal: 0,
      mapRepairTokens: estimateTokens(fixed),
    });
    expect(events.map((e) => e.status)).toEqual(["completed", "completed"]);
    expect(result.finalAnswer).toContain("共6组");
    expect(result.finalAnswer).not.toContain("共7组");
  });

  it.each([
    "bad json",
    receipt("s2", "错误节点"),
    receipt("s1", "已完成"),
    calculated("s1", "29-5=24", "余量24份").finalAnswer,
    calculated("s1", "30-6=24", "余量20份").finalAnswer,
    JSON.stringify({
      id: "s1",
      status: "completed",
      evidence: "30-6=24",
      answer: "余量24份",
      usedTool: "read_file",
    }),
  ])("fails closed after one unsuccessful repair: %s", async (replacement) => {
    const chat = vi.fn(async () => replacement);
    const execute = vi.fn(async () => calculated("s1", "30-6=25", "余量25份"));
    const { events, result } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery,
      pool: new TaskPool({ retry: { maxRetries: 1, initialBackoffMs: 0 } }),
      execute,
      repairClient: { chat },
    });
    expect(chat).toHaveBeenCalledOnce();
    expect(execute).toHaveBeenCalledOnce();
    expect(events.map((e) => e.status)).toEqual(["blocked", "skipped"]);
    expect(result.totalTokensSpent).toBe(3 + estimateTokens(replacement));
    expect(result.metrics).toMatchObject({
      mapRepairAttempts: 1,
      mapRepairFailed: 1,
      mapRepairSucceeded: 0,
      mapAcceptedSteps: 0,
    });
  });

  it("does not accept an unrelated verified field after a budget failure", async () => {
    const chat = vi.fn(async () => receipt("s1", "2+2=4"));
    const execute = vi.fn(async () => output(receipt("s1", "总价=150元")));
    const { result } = await runTaskMap({
      plan,
      query: query + "总价不超过100元。",
      pool: new TaskPool(),
      execute,
      repairClient: { chat },
    });
    expect(result.status).toBe("failed");
    expect(chat).toHaveBeenCalledOnce();
    expect(result.metrics.mapRepairFailed).toBe(1);
    expect(execute).toHaveBeenCalledOnce();
  });

  it.each(["blocked", "replan"] as const)("preserves an editor's %s signal", async (status) => {
    const chat = vi.fn(async () => receipt("s1", "确认前提缺失", status));
    const execute = vi.fn(async () => calculated("s1", "无法复核", "余量24份"));
    const { events, result } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery,
      pool: new TaskPool(),
      execute,
      repairClient: { chat },
    });
    expect(events[0]).toMatchObject({ status, accepted: false, detail: "确认前提缺失" });
    expect(result.metrics.mapReplan).toBe(Number(status === "replan"));
    expect(execute).toHaveBeenCalledOnce();
  });

  it("does not publish late results after cancellation", async () => {
    const controller = new AbortController();
    const chat = vi.fn(async () => {
      controller.abort();
      return calculated("s1", "30-6=24", "余量24份").finalAnswer;
    });
    const execute = vi.fn(async () => calculated("s1", "无法复核", "余量24份"));
    const { events, result } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery,
      pool: new TaskPool(),
      execute,
      repairClient: { chat },
      signal: controller.signal,
    });
    expect(chat).toHaveBeenCalledOnce();
    expect(execute).toHaveBeenCalledOnce();
    expect(result.status).toBe("failed");
    expect(events.every((event) => !event.accepted)).toBe(true);
    expect(result.metrics.mapRepairSucceeded).toBe(0);
  });

  it("does not expose an editor exception or lose the original check", async () => {
    const chat = vi.fn(async () => {
      throw new Error("private provider detail");
    });
    const execute = vi.fn(async () => calculated("s1", "无法复核", "余量24份"));
    const { result } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery,
      pool: new TaskPool(),
      execute,
      repairClient: { chat },
    });
    expect(result.status).toBe("failed");
    expect(result.finalAnswer).toContain("缺少可核验的计算式");
    expect(result.finalAnswer).not.toContain("private provider detail");
    expect(result.metrics.mapRepairFailed).toBe(1);
  });

  it.each([
    ["6×7=41", "余量41份"],
    ["30-6=24", "余量23份"],
    ["29-5=24", "余量24份"],
    ["已计算", "余量24份"],
  ])("blocks a completed calculation before downstream execution: %s", async (proof, answer) => {
    const execute = vi.fn(async () => calculated("s1", proof, answer));
    const { events, result } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery,
      pool: new TaskPool(),
      execute,
    });
    expect(execute).toHaveBeenCalledOnce();
    expect(events.map((e) => e.status)).toEqual(["blocked", "skipped"]);
    expect(result.status).toBe("failed");
    expect(result.metrics).toMatchObject({ mapAcceptedSteps: 0, mapCheckedSteps: 0 });
  });

  it("allows operands from an accepted predecessor and counts checked nodes", async () => {
    const execute = vi
      .fn()
      .mockResolvedValueOnce(calculated("s1", "30-6=24", "余量24份"))
      .mockResolvedValueOnce(calculated("s2", "24/4=6", "共6组"));
    const { result } = await runTaskMap({
      plan: calculationPlan,
      query: calculationQuery,
      pool: new TaskPool(),
      execute,
    });
    expect(execute).toHaveBeenCalledTimes(2);
    expect(result.status).toBe("completed");
    expect(result.metrics).toMatchObject({ mapAcceptedSteps: 2, mapCheckedSteps: 2 });
  });

  it("does not count a title or a receipt as a required final field", async () => {
    const execute = vi
      .fn()
      .mockResolvedValueOnce(calculated("s1", "合计=42元", "已查单价"))
      .mockResolvedValueOnce(output(receipt("s2", "已确认数量")));
    const { result } = await runTaskMap({
      plan: { ...plan, steps: plan.steps.map((step) => ({ ...step, title: "合计=42元" })) },
      query: "请先规划再执行。按“合计=N元”输出",
      pool: new TaskPool(),
      execute,
    });
    expect(result.status).toBe("failed");
    expect(result.finalAnswer).toContain("合计=N元");
    expect(result.metrics).toMatchObject({
      mapAcceptedSteps: 2,
      mapCheckedSteps: 0,
      intjVerificationFailed: 1,
    });
  });

  it.each([
    ["bad receipt", output("全做完了")],
    ["copied template", output(receipt("s1", "<交付物>"))],
    [
      "placeholder evidence",
      output(JSON.stringify({ id: "s1", status: "completed", evidence: "<依据>", answer: "已查" })),
    ],
    ["wrong id", output(receipt("s2", "wrong"))],
    [
      "empty answer",
      output(JSON.stringify({ id: "s1", status: "completed", evidence: "unchecked" })),
    ],
    ["failed worker", { ...output(receipt("s1", "foo")), status: "failed" as const }],
  ] as const)("blocks successors on %s", async (_, response) => {
    const execute = vi.fn(async () => response);
    const { events, result } = await runTaskMap({ plan, query, pool: new TaskPool(), execute });
    expect(execute).toHaveBeenCalledTimes(1);
    expect(result.status).toBe("failed");
    expect(events[1]?.status).toBe("skipped");
    expect(result.totalTokensSpent).toBe(3);
  });
  it("rejects claims of tool completion with absent or failed observations", async () => {
    const checked = {
      ...plan,
      steps: plan.steps.map((s) => ({ ...s, verification: "tool" as const })),
    };
    for (const [success, quote, accepted] of [
      [undefined, "合同报价", false],
      [false, "合同报价", false],
      [true, "假定工具成功", false],
      [true, "另一份报价", false],
      [true, "合同报价", true],
    ] as const) {
      const response = output(
        JSON.stringify({ ...JSON.parse(receipt("s1", quote)), usedTool: "read_file" }),
      );
      const execute = vi.fn(async (text: string) => {
        if (text.includes("确定投放量")) return output(receipt("s2", "第二步无工具"));
        if (success === undefined) return response;
        const step = output(response.finalAnswer);
        step.trajectory.push({
          timestamp: 1,
          durationMs: 1,
          state: {
            type: "observation",
            iteration: 1,
            toolResult: {
              toolName: "read_file",
              callId: "a",
              traceId: "t",
              durationMs: 1,
              success,
              output: "合同报价",
              businessStatus: success ? "success" : "failure",
            },
          },
        });
        return step;
      });
      const { events } = await runTaskMap({ plan: checked, query, pool: new TaskPool(), execute });
      expect(events[0]?.accepted).toBe(accepted);
      expect(execute).toHaveBeenCalledTimes(accepted ? 2 : 1);
    }
  });
});
