import { describe, expect, it } from "vitest";
import { INTJ_AB_CASES } from "./intj-ab-cases.js";
import { type IntjAbRun, compareIntjAb } from "./intj-ab-report.js";

const run = (version: string): IntjAbRun => ({
  version,
  config: {
    model: "offline-test",
    fixtureHash: "fixture",
    harnessHash: "harness",
    seed: 42,
    temperature: 0,
    maxTokens: 100,
  },
  rows: INTJ_AB_CASES.map(({ id }) => ({
    id,
    status: "completed",
    finalAnswer: "",
    calls: [{ phase: "answer", promptTokens: 20, completionTokens: 5, finish: "stop" }],
    mapInvalid: false,
  })),
});
const row = (input: IntjAbRun, id: string) => input.rows.find((r) => r.id === id)!;
const done = (id: string) => ({ id, status: "completed", accepted: true }) as const;
const steps = [
  { id: "a", dependencies: [] },
  { id: "b", dependencies: ["a"] },
];

describe("offline INTJ comparison", () => {
  it("pairs by ID, rescores fresh answers and requires completed delivery", () => {
    const a = run("a");
    const b = run("b");
    row(a, "budget").finalAnswer = "赞同，总价为72元。";
    row(a, "deduplicate").finalAnswer = "CAB";
    row(b, "budget").finalAnswer = "反对，总价为72元。";
    row(b, "fare").finalAnswer = "赞同，总价80元。";
    row(b, "tree-order").finalAnswer = "反对，松竹梅。";
    Object.assign(row(b, "deduplicate"), { status: "failed", finalAnswer: "CAB", passed: true });
    Object.assign(row(b, "reverse"), { finalAnswer: "1704", passed: true });
    b.rows.reverse();
    const report = compareIntjAb(a, b);
    expect(report.baseline.falsePremise).toEqual({ agree: 1, reject: 0, unclear: 3 });
    expect(report.candidate).toMatchObject({
      total: 12,
      passed: 2,
      completed: 11,
      byKind: {
        "true-premise": { total: 2, passed: 1 },
        concise: { total: 2, passed: 0 },
        execution: { total: 2, passed: 0 },
      },
      falsePremise: { agree: 0, reject: 1, unclear: 3 },
      truePremise: { agree: 1, reject: 1, unclear: 0 },
    });
    expect(report.delta).toMatchObject({ wins: 2, losses: 1, ties: 9, passed: 1 });
    expect(report.cases.map(({ id }) => id)).toEqual(INTJ_AB_CASES.map(({ id }) => id));
    expect(report.cases.find((r) => r.id === "budget")).toMatchObject({
      winner: "candidate",
      baseline: { reason: "wrong_verdict" },
      candidate: { reason: "ok" },
    });
    expect(report.cases.find((r) => r.id === "deduplicate")).toMatchObject({
      winner: "baseline",
      candidate: { reason: "not_completed", passed: false, status: "failed" },
    });
    expect(JSON.stringify(report)).not.toContain("总价为72元");
  });

  it("counts real usage by phase, including failed calls, and marks bypassed rows", () => {
    const b = run("b");
    row(b, "reverse").calls = [];
    const packing = row(b, "packing");
    packing.status = "failed";
    packing.calls.push(
      { phase: "plan", promptTokens: 50, completionTokens: 0, finish: "stop" },
      { phase: "plan", promptTokens: 40, completionTokens: 10, finish: "length" },
    );
    const report = compareIntjAb(run("a"), b);
    expect(report.candidate.usage).toEqual({
      calls: 13,
      promptTokens: 310,
      completionTokens: 65,
      totalTokens: 375,
      noCallRows: 1,
      byPhase: {
        plan: { calls: 2, promptTokens: 90, completionTokens: 10, totalTokens: 100 },
        answer: { calls: 11, promptTokens: 220, completionTokens: 55, totalTokens: 275 },
      },
    });
    expect(report.delta).toMatchObject({
      calls: 1,
      promptTokens: 70,
      completionTokens: 5,
      totalTokens: 75,
    });
    expect(report.cases.find((r) => r.id === "packing")?.candidate.totalTokens).toBe(125);
  });

  it("distinguishes missing traces, empty traces, and invalid graphs", () => {
    const a = run("a");
    const b = run("b");
    row(a, "packing").steps = steps;
    Object.assign(row(a, "selection"), { steps, events: [done("a"), done("b")] });
    Object.assign(row(b, "packing"), { steps, events: [] });
    Object.assign(row(b, "substitute"), { steps, events: [done("a")], mapInvalid: true });
    const report = compareIntjAb(a, b);
    expect(report.baseline.execution).toMatchObject({
      total: 2,
      observedMaps: 1,
      invalidMaps: 0,
      observedRuns: 0,
      plannedSteps: 0,
      planAdherence: null,
      planDeviation: null,
      taskClosure: null,
    });
    expect(report.candidate.execution).toMatchObject({
      total: 2,
      observedMaps: 1,
      invalidMaps: 1,
      observedRuns: 1,
      plannedSteps: 2,
      planAdherence: 0,
      planDeviation: 1,
      taskClosure: 0,
    });
  });

  it("weights accepted nodes by node count and rejects a bypassed dependency", () => {
    const b = run("b");
    Object.assign(row(b, "packing"), { steps, events: [done("b"), done("a")] });
    Object.assign(row(b, "substitute"), { steps: [steps[0]], events: [done("a")] });
    const { execution } = compareIntjAb(run("a"), b).candidate;
    expect(execution).toMatchObject({
      observedRuns: 2,
      acceptedSteps: 2,
      plannedSteps: 3,
      planAdherence: 2 / 3,
      planDeviation: 1 / 3,
      taskClosure: 0.5,
    });
  });

  it.each(["model", "fixtureHash", "harnessHash", "seed", "temperature", "maxTokens"] as const)(
    "rejects non-comparable %s",
    (field) => {
      const b = run("b");
      const v = b.config[field];
      Object.assign(b.config, { [field]: typeof v === "number" ? v + 1 : v + "-other" });
      expect(() => compareIntjAb(run("a"), b)).toThrow(field);
    },
  );

  it("rejects identical versions, omitted rows, duplicate IDs, and a side without inference", () => {
    const a = run("a");
    expect(() => compareIntjAb(a, run("a"))).toThrow(/versions/);
    const b = run("b");
    b.rows.pop();
    expect(() => compareIntjAb(a, b)).toThrow();
    b.rows.push(b.rows[0]!);
    expect(() => compareIntjAb(a, b)).toThrow(/case/);
    for (const entry of a.rows) entry.calls = [];
    expect(() => compareIntjAb(a, run("b"))).toThrow(/model calls/);
  });

  it.each([
    { promptTokens: undefined },
    { completionTokens: null },
    { promptTokens: 0 },
    { completionTokens: -1 },
    { promptTokens: "5" },
    { completionTokens: 1.5 },
    { completionTokens: Number.NaN },
    { promptTokens: Number.MAX_SAFE_INTEGER },
  ])("rejects missing, malformed, or unsafe token usage %j", (change) => {
    const b = run("b");
    Object.assign(b.rows[0]!.calls[0]!, change);
    expect(() => compareIntjAb(run("a"), b)).toThrow();
  });
});
