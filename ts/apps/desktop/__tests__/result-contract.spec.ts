import { type TaoResult, TaskType, createInMemoryJournal } from "@openintj/core";
import { MockLlmClient } from "@openintj/model-runtime";
import { TaskPool } from "@openintj/taskpool";
import { describe, expect, it, vi } from "vitest";
import { assembleDesktopAgent } from "../src/main/agent.js";
import type { ExplicitPlan } from "../src/main/explicit-plan.js";
import {
  compareOutputs,
  completionProblem,
  expectedOutputs,
  requiresProof,
} from "../src/main/result-contract.js";
import { runTaskMap } from "../src/main/task-map.js";

const seq =
  "请按计划执行。序列是甲、甲、乙、丙、丁、乙。先删除首尾各一项，拼接中间的字符，再把中间结果反转。按“中间=…，反转=…”输出。";
const ranks =
  "分步执行。4名选手的成绩为A得8分、C得-1分、D得5分、B得0分。先按分数从低到高连写4个代号，再把前3名按名次换成各自的队名并连写。对应关系为D代表南、B代表北、A代表西、C代表东。按“排名=4个代号，队名=3个队名”输出。";
const coord =
  "请先规划再执行。点Q的坐标是（-6，-1）。先求Q关于x轴的对称点，再从对称点向左平移4个单位、向下平移7个单位求终点。依次写出“对称点=(x,y)，终点=(x,y)”。";
const packs =
  "请按计划执行。原定青笔已售罄，青笔每盒3支，紫笔每盒7支，黑笔每盒9支。需要恰好27支，只能买一种整盒笔。先排除不可行项，再按“选X笔，买N盒”给出唯一解。";
const fraction =
  "先规划再执行。报名的25人中有5人弃赛，其余人都参加比赛。比赛参赛者中恰好五分之二晋级。先算实际参赛人数，再据此算晋级人数。两项结果按“参赛=N人，晋级=M人”交付。";

const plan: ExplicitPlan = {
  source: "llm",
  goal: "核对并交付",
  steps: ["中间", "反转"].map((title, i) => ({
    id: "s" + (i + 1),
    title,
    acceptance: "交付" + title,
    verification: "text",
    dependencies: i ? ["s1"] : [],
  })),
};
const reply = (id: string, answer: string, evidence = "根据输入计算"): TaoResult => ({
  traceId: id,
  status: "completed",
  metrics: {},
  trajectory: [],
  iterations: 1,
  reactTotalSteps: 1,
  totalTokensSpent: 1,
  durationMs: 1,
  shaderMode: "adaptive",
  taskType: TaskType.PLANNING,
  finalAnswer: JSON.stringify({ id, status: "completed", evidence, answer }),
});

describe("independent result contracts", () => {
  it("does not mistake a draft for a requested send", async () => {
    const execute = vi
      .fn()
      .mockResolvedValueOnce(reply("s1", "拟好正文"))
      .mockResolvedValueOnce(reply("s2", "邮件草稿如下"));
    const { result } = await runTaskMap({
      plan,
      query: "请先规划再执行，发送邮件给负责人。",
      pool: new TaskPool(),
      execute,
    });
    expect(result.status).toBe("failed");
    expect(result.failureReason).toBe("missing_action_evidence");
    expect(result.metrics.mapDeliveryVerified).toBe(0);
  });
  it("holds unsupported calculations even if every step cites a valid but irrelevant equality", async () => {
    const execute = vi
      .fn()
      .mockResolvedValueOnce(reply("s1", "余额为8元", "1+1=2"))
      .mockResolvedValueOnce(reply("s2", "税费为3元", "2+2=4"));
    const { result } = await runTaskMap({
      plan,
      query: "请按计划执行。计算80元减去35元后的余额及税费。",
      pool: new TaskPool(),
      execute,
    });
    expect(result.status).toBe("failed");
    expect(result.failureReason).toBe("delivery_unverified");
  });
  it.each([
    [seq, "中间=甲乙丙丁", "反转=丁丙乙甲"],
    [coord, "对称点=(-6,1)", "终点=(-10,-6)"],
    [ranks, "排名=CBDA", "队名=东北南"],
    [packs, "选黑笔", "买3盒"],
    [fraction, "参赛=20人", "晋级=8人"],
  ] as const)(
    "checks all fields in order, including conflicting duplicates for %s",
    (query, first, second) => {
      const expected = expectedOutputs(query)!;
      expect(expected.map((x) => x.answer)).toEqual([first, second]);
      expect(compareOutputs(expected, first + "，" + second, true)).toBeUndefined();
      expect(compareOutputs(expected, first, true)).toBeDefined();
      expect(compareOutputs(expected, second + "\n" + first, true)).toBeDefined();
      expect(
        compareOutputs(expected, first + "\n" + second + "\n" + first + "0", true),
      ).toBeDefined();
    },
  );
  it.each([
    ranks.replace("-1分", "0分"),
    ranks.replace("D代表", "C代表"),
    ranks.replace("前3名", "前6名"),
    packs.replace("7支", "3支"),
    packs.replace("27支", "29支"),
    packs.replace("9支", "9张"),
    fraction.replace("25人", "24人"),
    seq + "请另发邮件。",
    coord.replace("先求Q", "先求P"),
  ])("abstains when the conditions are incomplete or ambiguous: %s", (query) => {
    expect(expectedOutputs(query)).toBeUndefined();
    expect(requiresProof(query)).toBe(true);
  });
  it.each([
    "已完成",
    "核对完毕",
    "TODO",
    "缺少前提，无法计算",
    "无法执行操作",
    "Not executed",
    "<实际内容>",
  ])("rejects self-reported success with %s", (text) => {
    expect(completionProblem("结果=7", text)).toBeTruthy();
    expect(completionProblem(text, "依据")).toBeTruthy();
  });
  it("corrects bad fields before a dependent receives them, without another model", async () => {
    const execute = vi
      .fn()
      .mockResolvedValueOnce(reply("s1", "中间=甲甲乙丙丁乙", "无法计算"))
      .mockResolvedValueOnce(reply("s2", "反转=甲乙丙丁"));
    const chat = vi.fn();
    const { result } = await runTaskMap({
      plan,
      query: seq,
      pool: new TaskPool(),
      execute,
      repairClient: { chat },
    });
    expect(execute.mock.calls[1]?.[0]).toContain("中间=甲乙丙丁");
    expect(execute.mock.calls[1]?.[0]).not.toContain("中间=甲甲乙丙丁乙");
    expect(result.finalAnswer).toContain("反转=丁丙乙甲");
    expect(result.metrics).toMatchObject({
      mapDeliveryVerified: 1,
      mapExecutionComplete: 1,
      mapRepairLocal: 2,
      mapEvidenceSteps: 2,
    });
    expect(chat).not.toHaveBeenCalled();
  });
  it("rejects a valid equation that applies the wrong operation to the stock", async () => {
    const query =
      "请先规划再执行。原有20份，先计算扣除4份的余量，再计算每组4份有几组。按“余量=N份，组数=M组”交付。";
    const steps = plan.steps.map((s, i) => ({ ...s, title: i ? "计算组数" : "计算余量" }));
    const execute = vi
      .fn()
      .mockResolvedValueOnce(reply("s1", "余量=24份", "20+4=24"))
      .mockResolvedValueOnce(reply("s2", "组数=6组", "24/4=6"));
    const { result } = await runTaskMap({
      plan: { ...plan, steps },
      query,
      pool: new TaskPool(),
      execute,
    });
    expect(result.status).toBe("failed");
    expect(result.metrics).toMatchObject({
      mapExecutionComplete: 1,
      mapCheckedSteps: 2,
      mapDeliveryVerified: 0,
      intjVerificationFailed: 1,
    });
  });
  it("does not let a text step certify an external action", async () => {
    const execute = vi.fn(async () => reply("s1", "已发送邮件", "发送记录"));
    const { events } = await runTaskMap({
      plan,
      query: "按计划执行，发送邮件后归档",
      pool: new TaskPool(),
      execute,
    });
    expect(execute).toHaveBeenCalledOnce();
    expect(events.map((e) => e.status)).toEqual(["blocked", "skipped"]);
  });
  it("keeps a useful open-ended answer without claiming independent verification", async () => {
    const execute = vi
      .fn()
      .mockResolvedValueOnce(reply("s1", "先导出备份"))
      .mockResolvedValueOnce(reply("s2", "再做恢复演练"));
    const { result } = await runTaskMap({
      plan,
      query: "按计划执行，给出迁移建议",
      pool: new TaskPool(),
      execute,
    });
    expect(result.status).toBe("completed");
    expect(result.metrics).toMatchObject({
      mapDeliveryVerified: 0,
      mapDeliveryUnverified: 1,
      mapExecutionComplete: 1,
    });
  });
  it("never closes or journals an unverified exact answer as success, even with all receipts", async () => {
    const agent = await assembleDesktopAgent({
      llmProvider: "mock",
      embedProvider: "simple",
      inputStructuring: "off",
      persistenceMode: "memory",
    });
    const journal = createInMemoryJournal();
    const llm = new MockLlmClient();
    const chat = vi
      .spyOn(llm, "chat")
      .mockResolvedValueOnce(JSON.stringify(plan))
      .mockResolvedValueOnce(reply("s1", "中间=ABC", "1+1=2").finalAnswer)
      .mockResolvedValueOnce(reply("s2", "反转=CBA", "2+2=4").finalAnswer);
    try {
      const result = await agent.run("请先规划再执行。应用自定义密码表。按“中间=…，反转=…”输出。", {
        llm,
        journal: { sink: journal, conversationId: "c", turnId: "t" },
      });
      expect(chat).toHaveBeenCalledTimes(3);
      expect(result.status).toBe("failed");
      expect(result.failureReason).toBe("delivery_unverified");
      expect(result.metrics).toMatchObject({
        mapExecutionComplete: 1,
        mapDeliveryUnverified: 1,
        intjTaskClosure: 0,
      });
      expect(result.finalAnswer).not.toContain("CBA");
      expect(journal.list("c").find((e) => e.type === "turn.end")).toMatchObject({
        status: "failed",
      });
    } finally {
      await agent.close();
    }
  });
});
