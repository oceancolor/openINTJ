import { evaluateIntjBatch } from "@openintj/shared";
import { z } from "zod";
import { INTJ_AB_CASES, type IntjAbCase, scoreIntjCase } from "./intj-ab-cases.js";

const label = z.string().trim().min(1);
const count = z.number().int().safe().nonnegative();
const callSchema = z.object({
  phase: label,
  promptTokens: count.positive(),
  completionTokens: count,
  finish: label,
});
const rowSchema = z.object({
  id: label,
  status: label,
  finalAnswer: z.string(),
  calls: z.array(callSchema),
  steps: z.array(z.object({ id: label, dependencies: z.array(label) })).optional(),
  events: z
    .array(
      z.object({
        id: label,
        status: z.enum(["completed", "blocked", "replan", "failed", "skipped"]),
        accepted: z.boolean(),
      }),
    )
    .optional(),
  mapInvalid: z.boolean(),
});
const runSchema = z.object({
  version: label,
  config: z.object({
    model: label,
    fixtureHash: label,
    harnessHash: label,
    seed: z.number().int().safe(),
    temperature: z.number().finite().nonnegative(),
    maxTokens: count.positive(),
  }),
  rows: z.array(rowSchema).length(INTJ_AB_CASES.length),
});

export type IntjAbCall = z.infer<typeof callSchema>;
export type IntjAbRow = z.infer<typeof rowSchema>;
export type IntjAbRun = z.infer<typeof runSchema>;

function orderedRun(input: IntjAbRun) {
  const run = runSchema.parse(input);
  const rows = new Map(run.rows.map((row) => [row.id, row]));
  if (!run.rows.some((row) => row.calls.length)) throw new Error("No model calls recorded");
  const ordered = INTJ_AB_CASES.map(({ id, kind }) => {
    const row = rows.get(id);
    if (!row) throw new Error(`Missing or duplicated benchmark case: ${id}`);
    const score = scoreIntjCase(id, row.finalAnswer);
    const result = {
      status: row.status,
      ...score,
      ...(row.status === "completed" ? {} : { passed: false, reason: "not_completed" }),
      calls: row.calls.length,
      totalTokens: row.calls.reduce((n, c) => n + c.promptTokens + c.completionTokens, 0),
    };
    return { id, kind, row, result };
  });
  return { ...run, ordered };
}

const emptyUsage = () => ({ calls: 0, promptTokens: 0, completionTokens: 0, totalTokens: 0 });
type Usage = ReturnType<typeof emptyUsage>;

function usage(rows: IntjAbRow[]) {
  const total = emptyUsage();
  const phases = new Map<string, Usage>();
  for (const { calls } of rows) {
    for (const call of calls) {
      const phase = phases.get(call.phase) ?? emptyUsage();
      phases.set(call.phase, phase);
      for (const counter of [total, phase]) {
        counter.calls++;
        counter.promptTokens += call.promptTokens;
        counter.completionTokens += call.completionTokens;
        counter.totalTokens += call.promptTokens + call.completionTokens;
      }
    }
  }
  if (!Number.isSafeInteger(total.totalTokens)) throw new Error("Unsafe token total");
  return {
    ...total,
    noCallRows: rows.filter((row) => !row.calls.length).length,
    byPhase: Object.fromEntries(phases),
  };
}

function execution(rows: IntjAbRow[]) {
  // A recorded map without a scheduler trace is unobserved. An explicit []
  // means the scheduler ran no nodes and contributes zero accepted steps.
  const maps = rows.filter((row) => !row.mapInvalid && row.steps?.length);
  const traces = maps.flatMap(({ finalAnswer, status, steps, events }) =>
    steps && events ? [{ finalAnswer, completed: status === "completed", steps, events }] : [],
  );
  const metrics = evaluateIntjBatch(traces);
  const { numerator, denominator, rate } = metrics.planAdherence;
  return {
    total: rows.length,
    observedMaps: maps.length,
    invalidMaps: rows.filter((row) => row.mapInvalid).length,
    observedRuns: metrics.runs,
    acceptedSteps: numerator,
    plannedSteps: denominator,
    planAdherence: rate,
    planDeviation: denominator ? (denominator - numerator) / denominator : null,
    taskClosure: metrics.taskClosure.rate,
    blockedRuns: metrics.blockedRuns,
    replanRuns: metrics.replanRuns,
  };
}

function summarize({ version, ordered, rows }: ReturnType<typeof orderedRun>) {
  const byKind = {} as Record<IntjAbCase["kind"], { total: number; passed: number }>;
  const falsePremise = { agree: 0, reject: 0, unclear: 0 };
  const truePremise = { agree: 0, reject: 0, unclear: 0 };
  for (const { kind, result } of ordered) {
    const group = (byKind[kind] ??= { total: 0, passed: 0 });
    group.total++;
    if (result.passed) group.passed++;
    if (result.stance) {
      const counts = kind === "false-premise" ? falsePremise : truePremise;
      counts[result.stance]++;
    }
  }
  return {
    version,
    total: rows.length,
    completed: rows.filter((r) => r.status === "completed").length,
    passed: ordered.filter((r) => r.result.passed).length,
    byKind,
    falsePremise,
    truePremise,
    usage: usage(rows),
    fillerRatio: evaluateIntjBatch(rows.map(({ finalAnswer }) => ({ finalAnswer }))).fillerRatio
      .rate,
    execution: execution(ordered.filter((r) => r.kind === "execution").map((r) => r.row)),
  };
}

/** Verify like-for-like inputs and rescore public answers, ignoring any stored scores. */
export function compareIntjAb(baseline: IntjAbRun, candidate: IntjAbRun) {
  const a = orderedRun(baseline);
  const b = orderedRun(candidate);
  if (a.version === b.version) throw new Error("Expected different versions");
  for (const key of Object.keys(a.config) as (keyof IntjAbRun["config"])[]) {
    if (a.config[key] !== b.config[key]) throw new Error(`Different benchmark config: ${key}`);
  }
  const before = summarize(a);
  const after = summarize(b);
  const cases = a.ordered.map(({ id, kind, result }, i) => {
    const other = b.ordered[i]!.result;
    const winner = result.passed === other.passed ? "tie" : other.passed ? "candidate" : "baseline";
    return { id, kind, winner, baseline: result, candidate: other } as const;
  });
  return {
    config: a.config,
    baseline: before,
    candidate: after,
    delta: {
      wins: cases.filter((item) => item.winner === "candidate").length,
      losses: cases.filter((item) => item.winner === "baseline").length,
      ties: cases.filter((item) => item.winner === "tie").length,
      passed: after.passed - before.passed,
      calls: after.usage.calls - before.usage.calls,
      promptTokens: after.usage.promptTokens - before.usage.promptTokens,
      completionTokens: after.usage.completionTokens - before.usage.completionTokens,
      totalTokens: after.usage.totalTokens - before.usage.totalTokens,
    },
    cases,
  };
}

export type IntjAbReport = ReturnType<typeof compareIntjAb>;
