/**
 * P3-7 / RFC-026: LLM dynamic plan → bounded PlanGraph DAG.
 * Reverses RFC-007 "首期不做 LLM 动态拆图" under hard caps + template fallback.
 */
import { type LlmClient, TaskType } from "@openintj/core";
import { z } from "zod";
import { PlanGraph, buildPlanStep } from "./plan-graph.js";
import type { ParsedGoal, PlanStep } from "./types.js";

export const DYNAMIC_PLAN_ENV = "OPENINTJ_DYNAMIC_PLAN";
export const DYNAMIC_PLAN_MAX_NODES_ENV = "OPENINTJ_DYNAMIC_PLAN_MAX_NODES";
export const DYNAMIC_PLAN_MAX_DEPTH_ENV = "OPENINTJ_DYNAMIC_PLAN_MAX_DEPTH";

/** Conservative default tool/action surface for LLM-authored steps. */
export const DEFAULT_DYNAMIC_PLAN_ACTIONS = [
  "analyze",
  "design",
  "implement",
  "verify",
  "read",
  "modify",
  "search",
  "read_file",
  "write_file",
  "list_dir",
  "respond",
  "delegate_task",
] as const;

export interface DynamicPlanCaps {
  maxNodes: number;
  /** Longest dependency chain length (edges), inclusive of start. */
  maxDepth: number;
  allowedActions: ReadonlySet<string>;
}

export const resolveDynamicPlanEnabled = (env: NodeJS.ProcessEnv = process.env): boolean =>
  env[DYNAMIC_PLAN_ENV] === "1" || env[DYNAMIC_PLAN_ENV]?.toLowerCase() === "true";

export const resolveDynamicPlanCaps = (env: NodeJS.ProcessEnv = process.env): DynamicPlanCaps => {
  const nodes = Number.parseInt(env[DYNAMIC_PLAN_MAX_NODES_ENV] ?? "8", 10);
  const depth = Number.parseInt(env[DYNAMIC_PLAN_MAX_DEPTH_ENV] ?? "4", 10);
  const allowedRaw = env["OPENINTJ_DYNAMIC_PLAN_ACTIONS"]?.trim();
  const allowed = allowedRaw
    ? allowedRaw
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
    : [...DEFAULT_DYNAMIC_PLAN_ACTIONS];
  return {
    maxNodes: Number.isFinite(nodes) && nodes > 0 ? Math.min(nodes, 16) : 8,
    maxDepth: Number.isFinite(depth) && depth > 0 ? Math.min(depth, 8) : 4,
    allowedActions: new Set(allowed),
  };
};

const LlmStepSchema = z.object({
  stepId: z.string().min(1).max(32),
  action: z.string().min(1).max(64),
  description: z.string().min(1).max(240),
  dependencies: z.array(z.string().min(1).max(32)).max(8).default([]),
  params: z.record(z.string(), z.unknown()).optional(),
});

const LlmPlanSchema = z.object({
  steps: z.array(LlmStepSchema).min(1).max(16),
});

const extractJsonObject = (text: string): unknown => {
  const trimmed = text.trim();
  const fence = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const body = fence?.[1]?.trim() ?? trimmed;
  const start = body.indexOf("{");
  const end = body.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("dynamic plan: no JSON object in LLM output");
  return JSON.parse(body.slice(start, end + 1)) as unknown;
};

/** Longest path (edge count) in the DAG; cycles already rejected by PlanGraph. */
export const measurePlanDepth = (steps: readonly PlanStep[]): number => {
  const byId = new Map(steps.map((s) => [s.stepId, s]));
  const memo = new Map<string, number>();
  const visit = (id: string, stack: Set<string>): number => {
    if (memo.has(id)) return memo.get(id)!;
    if (stack.has(id)) return Number.POSITIVE_INFINITY;
    stack.add(id);
    const step = byId.get(id);
    let best = 0;
    for (const dep of step?.dependencies ?? []) {
      best = Math.max(best, 1 + visit(dep, stack));
    }
    stack.delete(id);
    memo.set(id, best);
    return best;
  };
  let max = 0;
  for (const s of steps) max = Math.max(max, visit(s.stepId, new Set()));
  return max;
};

export type DynamicPlanValidation = { ok: true; steps: PlanStep[] } | { ok: false; reason: string };

export const validateDynamicPlanSteps = (
  raw: unknown,
  caps: DynamicPlanCaps,
): DynamicPlanValidation => {
  let parsed: z.infer<typeof LlmPlanSchema>;
  try {
    parsed = LlmPlanSchema.parse(raw);
  } catch (error) {
    return {
      ok: false,
      reason: `schema: ${error instanceof Error ? error.message : String(error)}`,
    };
  }
  if (parsed.steps.length > caps.maxNodes) {
    return { ok: false, reason: `too many nodes (${parsed.steps.length} > ${caps.maxNodes})` };
  }
  const ids = new Set<string>();
  for (const s of parsed.steps) {
    if (ids.has(s.stepId)) return { ok: false, reason: `duplicate stepId ${s.stepId}` };
    ids.add(s.stepId);
    if (!caps.allowedActions.has(s.action)) {
      return { ok: false, reason: `action not allowed: ${s.action}` };
    }
  }
  for (const s of parsed.steps) {
    for (const d of s.dependencies) {
      if (!ids.has(d)) return { ok: false, reason: `missing dependency ${d} for ${s.stepId}` };
      if (d === s.stepId) return { ok: false, reason: `self-dependency ${s.stepId}` };
    }
  }
  const steps = parsed.steps.map((s) =>
    buildPlanStep({
      stepId: s.stepId,
      action: s.action,
      description: s.description,
      dependencies: s.dependencies,
      ...(s.params && Object.keys(s.params).length > 0 ? { params: s.params } : {}),
    }),
  );
  try {
    // PlanGraph asserts acyclicity.
    void new PlanGraph({
      goal: {
        goalId: "validate",
        rawInput: "",
        taskType: TaskType.GENERAL_CHAT,
        intent: "plan",
        entities: [],
        constraints: {},
        priority: 5,
        createdAt: Date.now() / 1000,
      },
      steps,
    });
  } catch (error) {
    return {
      ok: false,
      reason: `cycle: ${error instanceof Error ? error.message : String(error)}`,
    };
  }
  const depth = measurePlanDepth(steps);
  if (!Number.isFinite(depth) || depth > caps.maxDepth) {
    return { ok: false, reason: `depth ${depth} exceeds maxDepth ${caps.maxDepth}` };
  }
  return { ok: true, steps };
};

const PLAN_PROMPT = (goal: ParsedGoal, caps: DynamicPlanCaps): string =>
  [
    "You are a planning module for OpenINTJ. Output ONLY a JSON object:",
    '{"steps":[{"stepId":"s1","action":"...","description":"...","dependencies":[],"params":{}}]}',
    `Constraints: at most ${caps.maxNodes} steps; dependency chain depth <= ${caps.maxDepth};`,
    `actions must be one of: ${[...caps.allowedActions].join(", ")}.`,
    "No cycles. Prefer parallel independent steps when safe.",
    "Do not claim work is already done — only plan future steps.",
    `User goal intent=${goal.intent} taskType=${goal.taskType}`,
    `Raw input: ${goal.rawInput}`,
  ].join("\n");

export interface DynamicPlanResult {
  plan: PlanGraph;
  source: "llm" | "template_fallback";
  detail?: string;
}

/**
 * Ask LLM for a bounded DAG; on any failure return templateFallback.
 * Never invent a "completed" plan — steps stay pending.
 */
export const createDynamicPlan = async (opts: {
  goal: ParsedGoal;
  llm: LlmClient;
  templateFallback: PlanGraph;
  caps?: DynamicPlanCaps;
  signal?: AbortSignal;
}): Promise<DynamicPlanResult> => {
  const caps = opts.caps ?? resolveDynamicPlanCaps();
  try {
    const text = await opts.llm.chat([{ role: "user", content: PLAN_PROMPT(opts.goal, caps) }], {
      temperature: 0.2,
      maxTokens: 1200,
      ...(opts.signal ? { signal: opts.signal } : {}),
    });
    const json = extractJsonObject(text);
    const validated = validateDynamicPlanSteps(json, caps);
    if (!validated.ok) {
      return {
        plan: opts.templateFallback,
        source: "template_fallback",
        detail: validated.reason,
      };
    }
    return {
      plan: new PlanGraph({ goal: opts.goal, steps: validated.steps }),
      source: "llm",
    };
  } catch (error) {
    return {
      plan: opts.templateFallback,
      source: "template_fallback",
      detail: error instanceof Error ? error.message : String(error),
    };
  }
};
