import { describe, expect, it } from "vitest";
import { type IntjEvalEvent, evaluateIntjBatch, evaluateIntjRun } from "../src/intj-eval.js";

const steps = [
  { id: "backup", dependencies: [] },
  { id: "validate", dependencies: [] },
  { id: "switch", dependencies: ["backup", "validate"] },
];
const done = (id: string): IntjEvalEvent => ({ id, status: "completed", accepted: true });
const events = [done("validate"), done("backup"), done("switch")];
const finalAnswer = "迁移已完成。";
const unobserved = { numerator: 0, denominator: 0, rate: null };

describe("INTJ behavior metrics", () => {
  it("keeps absent observations distinct from failures", () => {
    const row = evaluateIntjRun({ finalAnswer: "  \n", assumptions: ["停机可接受"], steps });
    expect(row.fillerRatio).toEqual(unobserved);
    expect(row.assumptionRecall).toEqual(unobserved);
    expect(row.planAdherence).toEqual(unobserved);
    expect(row.taskClosure).toEqual(unobserved);
    expect(evaluateIntjBatch([])).toEqual({ ...row, runs: 0 });
    const idle = evaluateIntjRun({ finalAnswer, steps, events: [], completed: true });
    expect(idle.planAdherence).toEqual({ numerator: 0, denominator: 3, rate: 0 });
    expect(idle.taskClosure.rate).toBe(0);
  });

  it("measures only independent pleasantries in non-space Unicode code points", () => {
    const zh = evaluateIntjRun({ finalAnswer: "当然！很高兴为你解释。\n✅" });
    expect(zh.fillerRatio).toEqual({ numerator: 11, denominator: 12, rate: 11 / 12 });
    const en = evaluateIntjRun({ finalAnswer: "Sure! 4.\nHope this helps!" });
    expect(en.fillerRatio).toEqual({ numerator: 19, denominator: 21, rate: 19 / 21 });
  });

  it.each([
    "好的方案必须有验收标准。",
    "当然可以使用 SQLite，但不要并发写同一个库。",
    "“您好！”是常见开场白。",
    "Sure enough, the test failed.",
    "Echo the string 'Hope this helps!'",
    "Install the hello-world package.",
  ])("does not penalize substantive text or quotations in %s", (answer) => {
    expect(evaluateIntjRun({ finalAnswer: answer }).fillerRatio.rate).toBe(0);
  });

  it("requires an external label, merges aliases and keeps negation and signs", () => {
    const report = evaluateIntjRun({
      finalAnswer: "即使答案提到了停机可接受，也不能据此给假设识别计分。",
      assumptions: ["可用 ＧＰＵ。", "可用 GPU", "停机不可接受", "预算变动 -20%"],
      expectedAssumptions: [
        ["GPU 可用", "可用 GPU"],
        "GPU 可用。",
        "停机可接受",
        "预算变动 +20%",
        " ",
      ],
    });
    expect(report.assumptionRecall).toEqual({ numerator: 1, denominator: 3, rate: 1 / 3 });
    expect(evaluateIntjRun({ finalAnswer, expectedAssumptions: ["A"] }).assumptionRecall.rate).toBe(
      0,
    );
  });

  it("accepts either order of independent checks but never retroactively credits a bypass", () => {
    const success = evaluateIntjRun({ finalAnswer, steps, events });
    expect(success.planAdherence.rate).toBe(1);
    expect(success.taskClosure.rate).toBe(1);
    const bypass = evaluateIntjRun({
      finalAnswer,
      steps,
      events: [done("backup"), done("switch"), done("validate")],
      completed: true,
    });
    expect(bypass.planAdherence.rate).toBe(2 / 3);
    expect(bypass.taskClosure.rate).toBe(0);
    expect(evaluateIntjRun({ finalAnswer, steps, events, completed: false }).taskClosure.rate).toBe(
      0,
    );
  });

  it("will not infer acceptance from completed text or credit its dependent", () => {
    const row = evaluateIntjRun({
      finalAnswer,
      steps,
      events: [{ id: "backup", status: "completed" }, done("validate"), done("switch")],
    });
    expect(row.planAdherence.rate).toBe(1 / 3);
    expect(row.taskClosure.rate).toBe(0);
  });

  it("rejects duplicate or unplanned transitions even if every planned step was accepted", () => {
    for (const extra of [done("switch"), done("unplanned")]) {
      const row = evaluateIntjRun({ finalAnswer, steps, events: [...events, extra] });
      expect(row.planAdherence.numerator).toBe(3);
      expect(row.taskClosure.rate).toBe(0);
    }
  });

  it("micro-averages each denominator and counts blocked and replan runs only once", () => {
    const report = evaluateIntjBatch([
      { finalAnswer: "好的。", expectedAssumptions: ["a"], assumptions: ["A"], steps, events },
      {
        finalAnswer: "核对失败。",
        expectedAssumptions: ["a", "b", "c"],
        steps,
        events: [
          { id: "validate", status: "blocked" },
          { id: "backup", status: "blocked" },
          { id: "switch", status: "skipped" },
        ],
      },
      {
        finalAnswer: "",
        steps: [{ id: "review", dependencies: [] }],
        events: [{ id: "review", status: "replan" }],
      },
      { finalAnswer: "", completed: true },
      { finalAnswer: "" },
    ]);
    expect(report).toEqual({
      runs: 5,
      fillerRatio: { numerator: 3, denominator: 8, rate: 3 / 8 },
      assumptionRecall: { numerator: 1, denominator: 4, rate: 0.25 },
      planAdherence: { numerator: 3, denominator: 7, rate: 3 / 7 },
      taskClosure: { numerator: 2, denominator: 4, rate: 0.5 },
      blockedRuns: 1,
      replanRuns: 1,
    });
  });
});
