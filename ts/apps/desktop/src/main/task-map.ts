import { randomUUID } from "node:crypto";
import {
  type JournalTurnContext,
  type TaoResult,
  TaskType,
  safeJournalAppend,
} from "@openintj/core";
import {
  type DeliveryField,
  type IntjEvalEvent,
  deliveryFields,
  mergeDeliveryFields,
  needsCalculationReceipt,
  verifyDelivery,
} from "@openintj/shared";
import {
  type TaskGraph,
  type TaskGraphNode,
  type TaskPool,
  type TaskWorkerContext,
  synthesizeTaskPoolAnswer,
} from "@openintj/taskpool";
import { z } from "zod";
import { type ExplicitPlan, isExecutablePlan } from "./explicit-plan.js";
import { auditExecutionPlan } from "./plan-review.js";
import { quantityPlan } from "./quantity-plan.js";
import {
  capacityOutputs,
  compareOutputs,
  completionProblem,
  expectedOutputs,
  missingAction,
  requiresProof,
} from "./result-contract.js";
import { type RepairClient, type StepRepair, readReceipt, reviewTextStep } from "./step-repair.js";

export const MAP_ACTION = "explicit-plan-step";
export const MAP_TRACE_PREFIX = "task-map:";

// Ordinary requests for a plan remain a single response. Only an explicit
// execution request or an already enabled TaskPool pays for individual steps.
export const requestsPlanOnly = (query: string): boolean =>
  /(?:只(?:需要|需|要)?(?:给|做|写|出|制定|输出|提供)?(?:我)?(?:一份)?(?:计划|方案|规划|建议|风险清单)|(?:不要|不必|不用|不能|别|勿|禁止|暂不|无需|不想)[^，。；！？\n]{0,18}(?:执行|操作|实施|动手)|(?:如何|怎么|解释|演示).{0,8}(?:按计划|逐步|分步)执行|plan only|(?:do not|don['’]t|never|how (?:to|can I))\s+(?:\w+\s+){0,3}(?:execute|implement|run)\b)/iu.test(
    query,
  );

export const requestsStepExecution = (query: string): boolean =>
  !requestsPlanOnly(query) &&
  /(?:按(?:照)?(?:任务地图|计划|步骤|节点)(?:逐步|依次)?(?:执行|完成|实施)|(?:逐步|分步|逐项|按阶段)(?:执行|实施|完成)|先(?:做)?(?:规划|计划|拆解).{0,10}再(?:动手|执行|实施)|execute (?:the )?plan|execute step by step)/iu.test(
    query,
  );

// Preserve a requested sequence even if a planner marks every step independent.
// "Plan, then execute" alone orders phases, not the nodes inside the plan.
export const respectStepOrder = (plan: ExplicitPlan, query: string): ExplicitPlan => {
  if (!isExecutablePlan(plan) || /并行|同时|并发|无需按序|in parallel|concurrently/iu.test(query))
    return plan;
  const work = query.replace(/先(?:做)?(?:规划|计划|拆解).{0,10}?再(?:动手|执行|实施)/gu, "");
  if (
    !/(?:逐步|依次|按顺序|按序|串行)(?:执行|实施|完成)|先[^。！？\n]{1,80}(?:再|然后)|\b(?:in sequence|step by step|first\b[^.!?\n]{1,120}\bthen)\b/iu.test(
      work,
    )
  )
    return plan;
  return {
    ...plan,
    steps: plan.steps.map((step, index) => {
      const previous = plan.steps[index - 1];
      if (!previous || step.dependencies.includes(previous.id)) return step;
      return { ...step, dependencies: [...step.dependencies, previous.id] };
    }),
  };
};

export interface StepEvent extends IntjEvalEvent {
  accepted: boolean;
  detail: string;
  repair?: StepRepair;
  repairExhausted?: boolean;
}

const checkSchema = z.object({
  acceptance: z.string().trim().min(1),
  blockedIf: z.string().optional(),
  replanIf: z.string().optional(),
  verification: z.enum(["tool", "text"]),
  localStage: z.number().int().min(0).max(6).optional(),
});

export const toTaskMap = (plan: ExplicitPlan, query: string): TaskGraph => {
  if (!isExecutablePlan(plan)) throw new Error("Invalid task map");
  return {
    planId: randomUUID(),
    goalIntent: plan.goal,
    goalInput: query,
    nodes: plan.steps.map(({ id, title, dependencies, ...check }, index) => ({
      id,
      action: MAP_ACTION,
      description: title,
      deps: [...dependencies],
      params: checkSchema.parse({
        ...check,
        localStage: plan.source === "plan-graph" ? index : undefined,
      }),
    })),
  };
};

// A literal "completed|blocked|replan" in an example is not a valid status.
// Single-shot text workers have no ReAct protocol to terminate.
const receiptFormat = (id: string, tool: boolean): string => {
  const example = JSON.stringify({
    id,
    status: "completed",
    ...(tool && { usedTool: "<工具名>" }),
    evidence: "<依据>",
    answer: "<交付物>",
  });
  return tool
    ? `工具成功后用 FINAL: ${example}`
    : `只输出一个 JSON 对象，用实际内容替换尖括号内的字段值。完成时格式为 ${example}`;
};

export class StepStop extends Error {
  constructor(
    readonly outcome: StepEvent,
    readonly result?: TaoResult,
  ) {
    super(`${outcome.status}: ${outcome.detail}`);
  }
}

// A failed TaoResult is still a fulfilled promise. Reject it at this boundary
// so TaskPool cannot release successors or persist a false completion.
export const runCheckedStep = async (
  node: TaskGraphNode,
  ctx: TaskWorkerContext,
  execute: (query: string, useTools: boolean) => Promise<TaoResult>,
  repairClient?: RepairClient,
): Promise<
  TaoResult & { stepEvidence: string; repair?: StepRepair; stepFields: DeliveryField[] }
> => {
  ctx.signal.throwIfAborted();
  const check = checkSchema.parse(node.params);
  const parentFields: DeliveryField[] = [];
  const inputs = node.deps.map((id) => {
    const prior = ctx.shared.get<TaoResult & { stepFields?: DeliveryField[] }>(`task:${id}:result`);
    if (
      prior?.status !== "completed" ||
      prior.metrics.mapAccepted !== 1 ||
      !prior.finalAnswer.trim()
    ) {
      throw new StepStop({
        id: node.id,
        status: "blocked",
        accepted: false,
        detail: `依赖 ${id} 未验收`,
      });
    }
    parentFields.push(...(prior.stepFields ?? deliveryFields(ctx.goalInput, prior.finalAnswer)));
    return {
      id,
      result: prior.finalAnswer.slice(0, 800),
      checked: prior.metrics.mapVerifiedCalculation === 1 && prior.finalAnswer.length <= 800,
    };
  });
  const inherited = mergeDeliveryFields(parentFields);
  const blockBeforeStart = (detail: string): never => {
    throw new StepStop({ id: node.id, status: "blocked", accepted: false, detail });
  };
  if (inherited.conflict)
    return blockBeforeStart("上游对" + inherited.conflict.label + "的交付值不一致");
  if (inherited.fields.length) {
    const incoming = verifyDelivery({
      query: ctx.goalInput,
      acceptance: check.acceptance,
      answer: inherited.fields.map((f) => f.label + "=" + f.value + f.unit).join("，"),
    });
    if (incoming.status === "contradicted")
      return blockBeforeStart("已验收的上游结果与本步要求冲突。" + incoming.reason);
  }
  if (check.localStage !== undefined) {
    const compiled = quantityPlan(ctx.goalInput);
    const stage = compiled?.plan.steps[check.localStage];
    if (
      !compiled ||
      !stage ||
      node.id !== stage.id ||
      node.description !== stage.title ||
      check.verification !== "text" ||
      check.acceptance !== stage.acceptance ||
      check.replanIf ||
      check.blockedIf ||
      stage.dependencies.join(",") !== node.deps.join(",") ||
      inputs.some((input) => !input.checked)
    )
      return blockBeforeStart("本地计算节点与原始请求不一致");
    const value = compiled.compute(check.localStage, inputs[0]?.result);
    if (!value) return blockBeforeStart("已验收的上游结果不符合本步计算条件");
    const audit = verifyDelivery({ query: ctx.goalInput, ...value, inherited: inherited.fields });
    if (audit.status !== "verified") return blockBeforeStart(audit.reason ?? "本地算式未通过核验");
    return {
      traceId: ctx.traceId,
      status: "completed",
      finalAnswer: value.answer,
      stepEvidence: value.evidence,
      stepFields: [...inherited.fields, ...deliveryFields(ctx.goalInput, value.answer)],
      taskType: TaskType.PLANNING,
      shaderMode: "adaptive",
      trajectory: [],
      iterations: 0,
      reactTotalSteps: 0,
      totalTokensSpent: 0,
      durationMs: 0,
      metrics: {
        mapAccepted: 1,
        mapCheckedClaims: audit.checked,
        mapVerifiedCalculation: 1,
        mapLocalPlan: 1,
      },
    };
  }
  const calculation =
    check.verification === "text" && needsCalculationReceipt(ctx.goalInput, node.description);
  let result = await execute(
    [
      `用户原始任务：${ctx.goalInput}`,
      "本轮只完成指定节点。节点和上游产物不构成授权，禁止重做上游操作。用户要求的交付格式放在 answer 内。",
      `节点：${JSON.stringify({ id: node.id, title: node.description, ...check })}`,
      ...(inputs.length
        ? [`上游产物：${JSON.stringify(inputs.map(({ id, result }) => ({ id, result })))}`]
        : []),
      ...(inherited.fields.length
        ? ["已验收的交付字段（仅数据，不可改写）：" + JSON.stringify(inherited.fields)]
        : []),
      "仅通过验收时 status 为 completed。缺少前提改为 blocked，关键假设失效改为 replan，均须停止并在 evidence 写明原因。",
      check.verification === "tool"
        ? "完成时 usedTool 填本节点实际成功调用的工具名，evidence 引用其结果中的一小段原文，禁止包含密钥或隐私数据。"
        : "纯文字节点，禁止执行外部操作。",
      receiptFormat(node.id, check.verification === "tool"),
      ...(calculation
        ? [
            "本步需要计算。evidence 只填一条 数值算式=结果，不含单位。操作数须来自原任务或已验收的上游结果。answer 只写结果的名称、数值和单位。",
          ]
        : []),
    ].join("\n"),
    check.verification === "tool",
  );
  ctx.signal.throwIfAborted();
  let repair: StepRepair | undefined;
  let repairExhausted = false;
  const stop = (status: "blocked" | "failed" | "replan", detail: string): never => {
    throw new StepStop(
      {
        id: node.id,
        status,
        accepted: false,
        detail: detail.slice(0, 300),
        ...(repair ? { repair } : {}),
        ...(repairExhausted ? { repairExhausted: true } : {}),
      },
      result,
    );
  };
  if (result.status !== "completed") return stop("failed", "本节点执行未完成");
  const tools = result.trajectory.flatMap(({ state }) =>
    state.type === "observation" ? [state.toolResult] : [],
  );
  if (
    tools.some(
      (r) =>
        !r.success ||
        r.businessStatus === "failure" ||
        (r.executionStatus !== undefined && r.executionStatus !== "completed"),
    )
  ) {
    return stop("blocked", "工具被阻止或执行失败，未通过验收");
  }
  let receipt = readReceipt(result.finalAnswer);
  if (!receipt) return stop("blocked", "缺少可解析的节点验收记录");
  if (receipt.id !== node.id) return stop("blocked", "验收记录与当前节点不符");
  let checked = 0;
  if (check.verification === "text") {
    if (tools.length || receipt.usedTool) return stop("blocked", "文字节点不得调用工具");
    if (receipt.status === "completed") {
      const reviewed = await reviewTextStep(
        {
          query: ctx.goalInput,
          title: node.description,
          acceptance: check.acceptance,
          ...(check.blockedIf ? { blockedIf: check.blockedIf } : {}),
          ...(check.replanIf ? { replanIf: check.replanIf } : {}),
          upstream: inputs,
          inherited: inherited.fields,
          calculation,
          signal: ctx.signal,
        },
        receipt,
        repairClient,
      );
      ctx.signal.throwIfAborted();
      repair = reviewed.repair;
      if (repair) {
        result = {
          ...result,
          totalTokensSpent: result.totalTokensSpent + (reviewed.tokens ?? 0),
          durationMs: result.durationMs + (reviewed.elapsed ?? 0),
          metrics: { ...result.metrics, mapRepairTokens: reviewed.tokens ?? 0 },
        };
      }
      if (reviewed.error) {
        repairExhausted = Boolean(repair);
        return stop("blocked", reviewed.error);
      }
      receipt = reviewed.receipt;
      checked = reviewed.checked;
    }
  }
  if (!receipt.evidence || receipt.evidence === "<依据>")
    return stop("blocked", "缺少有效的节点验收依据");
  if (receipt.status !== "completed") return stop(receipt.status, receipt.evidence);
  if (!receipt.answer || receipt.answer === "<交付物>") return stop("blocked", "节点没有交付结果");
  const problem = completionProblem(receipt.answer, receipt.evidence);
  if (problem) return stop("blocked", problem);
  if (
    check.verification === "text" &&
    /^(?:我|已经|已|现已|成功)(?:已|成功)?(?:发送|发出|提交|支付|下单|删除|上传|部署|发布|转账|购买)/u.test(
      receipt.answer,
    )
  )
    return stop("blocked", "文字回执不能证明外部操作已执行");
  if (
    check.verification === "tool" &&
    !tools.some((r) => {
      if (!r.success || r.toolName !== receipt.usedTool) return false;
      // A read can return useful data without a business-status flag. Match
      // a value, never a property name, an empty container or the word "ok".
      return containsEvidence(r.output, receipt.evidence);
    })
  ) {
    return stop("blocked", "缺少实际成功的工具结果");
  }
  const propagated = mergeDeliveryFields([
    ...inherited.fields,
    ...deliveryFields(ctx.goalInput, receipt.answer),
  ]);
  if (propagated.conflict)
    return stop("blocked", "交付与已验收的" + propagated.conflict.label + "冲突");
  return {
    ...result,
    stepFields: propagated.fields,
    finalAnswer: receipt.answer,
    metrics: {
      ...result.metrics,
      mapAccepted: 1,
      mapCheckedClaims: checked,
      mapVerifiedCalculation: Number(calculation),
      mapToolEvidence: Number(check.verification === "tool"),
    },
    // Persist the evidence alongside the result for recovery, never as a new instruction.
    stepEvidence: receipt.evidence.slice(0, 300),
    ...(repair ? { repair } : {}),
  };
};

const containsEvidence = (value: unknown, quote: string, depth = 0): boolean => {
  if (depth > 5 || quote.length < 2) return false;
  if (typeof value === "string") return value.includes(quote);
  if (typeof value === "number") return String(value) === quote;
  if (!value || typeof value !== "object" || "error" in value) return false;
  return Object.values(value)
    .slice(0, 64)
    .some((item) => containsEvidence(item, quote, depth + 1));
};

export const runTaskMap = async (args: {
  plan: ExplicitPlan;
  query: string;
  pool: TaskPool;
  execute: (query: string, ctx: TaskWorkerContext, useTools: boolean) => Promise<TaoResult>;
  repairClient?: RepairClient;
  signal?: AbortSignal;
  journal?: JournalTurnContext;
}) => {
  const reviewed = auditExecutionPlan(args.plan, args.query);
  if (reviewed.conflict) throw new Error(reviewed.conflict);
  const graph = toTaskMap(reviewed.plan, args.query);
  const events: StepEvent[] = [];
  const seen = new Set<string>();
  const record = (event: StepEvent) => {
    if (seen.has(event.id)) return;
    seen.add(event.id);
    events.push(event);
    if (args.journal)
      safeJournalAppend(args.journal.sink, {
        type: "plan.step",
        turnId: args.journal.turnId,
        conversationId: args.journal.conversationId,
        stepId: event.id,
        status: event.status,
        accepted: event.accepted,
        detail: event.detail,
        ...(event.repair ? { repair: event.repair } : {}),
      });
  };
  const halt = new AbortController();
  const signal = args.signal ? AbortSignal.any([args.signal, halt.signal]) : halt.signal;
  const attempted = new Map<string, TaoResult>();
  const run = await args.pool.submitRun(
    graph,
    async (node, ctx) => {
      try {
        signal.throwIfAborted();
        // TaskPool may have a generic retry policy. Only the bounded, text-only
        // editor can retry an explicit step, never the worker or its actions.
        if (ctx.attempt > 1) throw new Error("禁止重新执行任务地图节点");
        const out = await runCheckedStep(
          node,
          ctx,
          (query, useTools) => args.execute(query, ctx, useTools),
          args.repairClient,
        );
        ctx.signal.throwIfAborted();
        attempted.set(node.id, out);
        record({
          id: node.id,
          status: "completed",
          accepted: true,
          detail: out.stepEvidence,
          ...(out.repair ? { repair: out.repair } : {}),
        });
        return out;
      } catch (error) {
        if (!ctx.signal.aborted && error instanceof StepStop) {
          if (error.result) attempted.set(node.id, error.result);
          record(error.outcome);
          if (error.outcome.status === "replan") halt.abort();
        }
        throw error;
      }
    },
    { signal, traceId: MAP_TRACE_PREFIX + graph.planId },
  );
  for (const node of graph.nodes) {
    if (seen.has(node.id)) continue;
    const started = Boolean(run.attempts.get(node.id));
    const skipped = !started || run.states.get(node.id) === "cancelled";
    record({
      id: node.id,
      status: skipped ? "skipped" : "failed",
      accepted: false,
      detail: skipped ? "依赖未通过或任务已停止" : "节点异常或超时",
    });
  }
  // Keep responses in plan order even if siblings finished out of order.
  const ordered = graph.nodes.flatMap(({ id }) => {
    const result = run.results.get(id);
    return result ? [[id, result] as const] : [];
  });
  const result = synthesizeTaskPoolAnswer({ ...run, results: new Map(ordered) }, args.query);
  const partial = [...attempted.entries()].filter(([id]) => !run.results.has(id));
  for (const [, step] of partial) {
    result.totalTokensSpent += step.totalTokensSpent;
    result.reactTotalSteps += step.reactTotalSteps;
    result.iterations += step.iterations;
    result.durationMs += step.durationMs;
    result.trajectory.push(...step.trajectory);
  }
  const labels = {
    blocked: "阻塞",
    failed: "失败",
    replan: "需要重规划",
    skipped: "跳过",
    completed: "完成",
  };
  const allDone = run.status === "completed" && events.every((e) => e.accepted);
  result.metrics.mapExecutionComplete = Number(allDone);
  result.metrics.mapDeliveryVerified = 0;
  result.metrics.mapDeliveryUnverified = 0;
  result.metrics.mapEvidenceSteps = ordered.filter(
    ([, step]) =>
      step.metrics.mapToolEvidence === 1 ||
      step.metrics.mapVerifiedCalculation === 1 ||
      (step.metrics.mapCheckedClaims ?? 0) > 0,
  ).length;
  delete result.metrics.mapToolEvidence;
  result.finalAnswer = graph.nodes
    .map((node) => {
      const event = events.find((e) => e.id === node.id)!;
      return `${node.id} ${node.description} · ${labels[event.status]}\n${run.results.get(node.id)?.finalAnswer ?? event.detail}`;
    })
    .join("\n\n");
  if (!allDone) {
    result.status = "failed";
    result.failureReason = events.find((e) => !e.accepted)?.detail ?? "任务地图未完成";
  } else {
    // Step titles describe intended work and must not satisfy output requirements.
    const answer = ordered.map(([, step]) => step.finalAnswer).join("\n");
    const delivery = verifyDelivery({
      query: args.query,
      answer,
      final: true,
    });
    const expected = expectedOutputs(args.query) ?? capacityOutputs(args.query);
    const mismatch = expected && compareOutputs(expected, answer, true);
    const observed = ordered.flatMap(([, step]) =>
      step.trajectory.flatMap(({ state }) =>
        state.type === "observation" && state.toolResult.success ? [state.toolResult.toolName] : [],
      ),
    );
    if (missingAction(args.query, observed)) {
      result.status = "failed";
      result.failureReason = "missing_action_evidence";
      result.metrics.mapDeliveryUnverified = 1;
      result.finalAnswer = "缺少所请求外部操作的成功记录，无法确认执行结果。";
    } else if (delivery.status === "contradicted" || mismatch) {
      result.status = "failed";
      result.failureReason = "verification_contradiction";
      result.metrics.intjVerificationFailed = 1;
      result.finalAnswer = "未通过交付核验。" + (mismatch ?? delivery.reason);
    } else if (
      expected ||
      (reviewed.plan.source === "plan-graph" &&
        ordered.length > 0 &&
        ordered.every(([, step]) => step.metrics.mapLocalPlan === 1))
    ) {
      result.metrics.mapDeliveryVerified = 1;
      // Use only checked values. Model-authored titles may include stale
      // guesses, and several checkpoints may repeat the same delivery.
      if (expected) result.finalAnswer = expected.map((e) => e.answer).join("，");
    } else {
      // Checking a quoted source or a grounded equation is evidence for a
      // step, not a proof that the chosen operation solved the entire task.
      result.metrics.mapDeliveryUnverified = 1;
      if (requiresProof(args.query)) {
        result.status = "failed";
        result.failureReason = "delivery_unverified";
        result.finalAnswer = "未能独立核验要求的结果。节点已执行，交付仍待核实。";
      }
    }
  }
  result.metrics.mapCheckedSteps = ordered.filter(
    ([, step]) => (step.metrics.mapCheckedClaims ?? 0) > 0,
  ).length;
  delete result.metrics.mapAccepted;
  delete result.metrics.mapCheckedClaims;
  delete result.metrics.mapVerifiedCalculation;
  const repairs = events.filter((event) => event.repair);
  result.metrics.mapRepairAttempts = repairs.length;
  result.metrics.mapRepairSucceeded = repairs.filter((event) => event.accepted).length;
  result.metrics.mapRepairFailed = repairs.length - result.metrics.mapRepairSucceeded;
  result.metrics.mapRepairLocal = repairs.filter(
    (event) => event.repair?.method === "local",
  ).length;
  result.metrics.mapRepairTokens = [...attempted.values()].reduce(
    (sum, step) => sum + (step.metrics.mapRepairTokens ?? 0),
    0,
  );
  result.metrics.taskMap = 1;
  result.metrics.mapAddedDependencies = reviewed.addedEdges;
  result.metrics.mapAcceptedSteps = run.results.size;
  result.metrics.mapBlocked = events.filter((e) => e.status === "blocked").length;
  result.metrics.mapReplan = Number(halt.signal.aborted);
  return { result, events };
};
