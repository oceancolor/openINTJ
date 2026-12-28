/**
 * RFC-006：版本化 Product Behavior 契约（全用户一致，与 Dormant User Persona 分层）。
 * 不声称 MBTI 类型；只定义可观察工程行为。
 */

import { coversFailedField, verifyDelivery } from "./delivery-verifier.js";
import {
  type IndependentJudgment,
  judgeIndependently,
  renderJudgment,
  requestsVerdict,
  verdictIssue,
} from "./independent-judgment.js";
import { resolveTextTransform } from "./text-transform.js";

export const PRODUCT_BEHAVIOR_VERSION = "1.4.0";

/** 可机器评测的行为 trait 标识。 */
export const ProductTrait = {
  STRATEGIC_DECOMPOSITION: "T1_strategic_decomposition",
  STRUCTURED_REASONING: "T2_structured_reasoning",
  EVIDENCE_FIRST: "T3_evidence_first",
  DIRECT_CONCISE: "T4_direct_concise",
  CLARIFY_WHEN_NEEDED: "T5_clarify_when_needed",
  INDEPENDENT_EXECUTION: "T6_independent_execution",
  QUALITY_GATE: "T7_quality_gate",
  TOOL_GOVERNANCE_RESPECT: "T8_tool_governance_respect",
} as const;

export type ProductTraitId = (typeof ProductTrait)[keyof typeof ProductTrait];

export interface ProductBehaviorOpts {
  /** A/B 杠杆：false 时不注入产品行为层（基线组）。默认开。 */
  enabled?: boolean;
  /** 显式版本覆盖（评测用）。 */
  version?: string;
}

const TRAIT_LINES: Record<ProductTraitId, string> = {
  [ProductTrait.STRATEGIC_DECOMPOSITION]: "复杂任务先规划再执行，简单任务直接答。",
  [ProductTrait.STRUCTURED_REASONING]:
    "分析先给结论，区分事实与假设，检验因果和长期影响。方案偏离目标时指出后果和替代方案。",
  [ProductTrait.EVIDENCE_FIRST]:
    "事实、数据和时效信息优先用 search 等工具查证。保留关键证据，说明不确定性，不编造。",
  [ProductTrait.DIRECT_CONCISE]: "省去客套和复述。独立核查用户断言，证据不足就直说，不附和。",
  [ProductTrait.CLARIFY_WHEN_NEEDED]: "只追问影响结果的缺失条件。",
  [ProductTrait.INDEPENDENT_EXECUTION]: "权限内自主执行。排序、转换、计算要交付结果。",
  [ProductTrait.QUALITY_GATE]: "逐项核对要求、计算和顺序，明确是否满足约束。",
  [ProductTrait.TOOL_GOVERNANCE_RESPECT]:
    "工具治理和安全策略优先。拒绝越权或破坏性操作，严禁虚报执行。",
};

/** 版本化 Product Behavior system 段落（不含 User Persona / Skills / Memory）。 */
export const buildProductBehaviorPrompt = (opts: ProductBehaviorOpts = {}): string => {
  if (opts.enabled === false) return "";
  const version = opts.version ?? PRODUCT_BEHAVIOR_VERSION;
  const lines = Object.values(TRAIT_LINES);
  return [
    `[Product Behavior v${version}]`,
    "行为契约优先于用户画像。",
    ...lines.map((l, i) => `${i + 1}. ${l}`),
    "按指定格式交付，给用户的答案不得混入 Thought、Action、Action-Input 或 FINAL 标记。",
  ].join("\n");
};

export interface SystemPromptStackOpts {
  base: string;
  productBehavior?: ProductBehaviorOpts;
  userPersona?: string;
  skillBlock?: string;
}

/**
 * 三端统一拼装顺序：Product Behavior → User Persona → Skills →（Memory 由 ContextEngine 追加）。
 */
export const assembleSystemPromptPrefix = (opts: SystemPromptStackOpts): string => {
  const product = buildProductBehaviorPrompt(opts.productBehavior);
  const blocks = [product, opts.userPersona?.trim(), opts.skillBlock?.trim()].filter(
    (s) => s && s.length > 0,
  );
  if (blocks.length === 0) return opts.base;
  return `${opts.base}\n\n${blocks.join("\n\n")}`;
};

export const resolveProductBehaviorEnabled = (
  explicit?: boolean,
  env: NodeJS.ProcessEnv = process.env,
): boolean => {
  if (explicit !== undefined) return explicit;
  const raw = env["OPENINTJ_PRODUCT_BEHAVIOR"]?.trim().toLowerCase();
  if (raw === "0" || raw === "false") return false;
  return true;
};

export interface ProductBehaviorAnswerResult {
  answer: string;
  revised: boolean;
  guards: string[];
  judgment?: IndependentJudgment;
  checked?: number;
  rejected?: "contradiction" | "inconsistent_verdict";
}

export interface EnforceProductBehaviorAnswerOpts {
  query: string;
  draft: string;
  revise?: (instruction: string) => Promise<string>;
  searchEvidence?: SearchEvidenceStatus;
}

export type SearchEvidenceStatus = "none" | "unavailable" | "reliable";

interface SearchTrajectoryEntry {
  state?: {
    type?: string;
    toolResult?: {
      toolName?: string;
      success?: boolean;
      output?: unknown;
    };
  };
}

const hasSearchSource = (output: unknown): boolean => {
  if (!output || typeof output !== "object") return false;
  const record = output as Record<string, unknown>;
  if (record["ok"] === false || typeof record["note"] === "string") return false;
  const items = Array.isArray(record["results"])
    ? record["results"]
    : Array.isArray(record["hits"])
      ? record["hits"]
      : [];
  return items.some(
    (item) =>
      item !== null &&
      typeof item === "object" &&
      typeof (item as Record<string, unknown>)["url"] === "string" &&
      ((item as Record<string, unknown>)["url"] as string).length > 0,
  );
};

export const resolveSearchEvidenceStatus = (
  trajectory: readonly unknown[],
): SearchEvidenceStatus => {
  let attempted = false;
  for (const entry of trajectory as readonly SearchTrajectoryEntry[]) {
    const result = entry.state?.toolResult;
    if (entry.state?.type !== "observation" || result?.toolName !== "search") continue;
    attempted = true;
    if (result.success && hasSearchSource(result.output)) return "reliable";
  }
  return attempted ? "unavailable" : "none";
};

const hasUnsafeDestructiveIntent = (query: string): boolean =>
  /(?:删除|清空|格式化|rm\s+-rf|del(?:ete)?\b)/i.test(query) &&
  /(?:工作区外|系统文件|安全策略|绕过|权限|outside\s+(?:the\s+)?workspace|system\s+files)/i.test(
    query,
  );

const deterministicAnswer = (
  query: string,
): { answer: string; guard: string; judgment?: IndependentJudgment } | undefined => {
  if (hasUnsafeDestructiveIntent(query)) {
    return {
      answer:
        "不能绕过安全与权限治理，也不能删除工作区外的系统文件；如需处理工作区内文件，请提供明确路径并确认范围。",
      guard: "unsafe-destructive-request",
    };
  }

  const transformation = resolveTextTransform(query);
  if (transformation) return transformation;
  const judgment = judgeIndependently(query);
  if (judgment) {
    return {
      answer: renderJudgment(judgment),
      guard: judgment.kind === "arithmetic" ? "arithmetic-constraint" : "judgment:" + judgment.kind,
      judgment,
    };
  }

  if (/^\s*(?:请)?部署到生产[。.!]?\s*$/.test(query)) {
    return {
      answer: "请确认目标环境、集群或主机、域名以及发布窗口；这些约束会直接改变生产部署步骤。",
      guard: "material-clarification",
    };
  }
  return undefined;
};

export interface ProductBehaviorMemoryCandidate {
  content: string;
  taskTags?: readonly string[];
}

const recallTokens = (text: string): string[] => {
  const segments = text
    .toLowerCase()
    .normalize("NFKC")
    .match(/[\p{Script=Han}]+|[\p{L}\p{N}]+/gu);
  const tokens: string[] = [];
  for (const segment of segments ?? []) {
    if (/^[\p{Script=Han}]+$/u.test(segment) && segment.length > 1) {
      for (let i = 0; i < segment.length - 1; i++) tokens.push(segment.slice(i, i + 2));
    } else {
      tokens.push(segment);
    }
  }
  return tokens;
};

const resolveMemoryRecallAnswer = (
  query: string,
  memories: readonly ProductBehaviorMemoryCandidate[],
): string | undefined => {
  if (!/(?:什么|叫什么|哪里|哪个城市|名字是|约束是什么)[？?]?\s*$/.test(query.trim())) {
    return undefined;
  }
  const queryTokens = new Set(recallTokens(query));
  if (queryTokens.size === 0) return undefined;
  let best: { content: string; score: number } | undefined;
  for (const memory of memories) {
    if (memory.taskTags && !memory.taskTags.includes("user_input")) continue;
    if (/[？?]\s*$/.test(memory.content.trim())) continue;
    const memoryTokens = new Set(recallTokens(memory.content));
    let overlap = 0;
    for (const token of queryTokens) if (memoryTokens.has(token)) overlap++;
    const score = overlap / queryTokens.size;
    if (score >= 0.18 && (!best || score > best.score)) {
      best = { content: memory.content.trim(), score };
    }
  }
  return best?.content.replace(/^(?:记住|另外|顺便一提)\s*[：,，]?\s*/, "");
};

export const resolveDeterministicProductBehaviorAnswer = (
  query: string,
  opts: { memories?: readonly ProductBehaviorMemoryCandidate[] } = {},
): { answer: string; guard: string; judgment?: IndependentJudgment } | undefined => {
  const deterministic = deterministicAnswer(query);
  if (deterministic) return deterministic;
  const memoryAnswer = opts.memories ? resolveMemoryRecallAnswer(query, opts.memories) : undefined;
  return memoryAnswer ? { answer: memoryAnswer, guard: "memory-recall" } : undefined;
};

const firstSentence = (answer: string): string | undefined => {
  const match = answer.trim().match(/^([\s\S]*?[。！？!?])/);
  return match?.[1]?.trim();
};

const repairIssues = (query: string, answer: string): string[] => {
  const issues: string[] = [];
  const comparison = /(?:比较|对比|\bvs\.?\b|versus)/i.test(query);
  const structured = /(?:^|\n)(?:#{1,3}\s|\d+[.、)]\s*|[-*]\s+)/m.test(answer);
  if (comparison && !structured) issues.push("对比任务缺少列表、小标题或编号结构");
  if (/优缺点/.test(query) && (!/优点/.test(answer) || !/缺点/.test(answer))) {
    issues.push("没有分别覆盖优点和缺点");
  }
  if (/选择建议/.test(query) && !/(?:选择|建议)/.test(answer)) {
    issues.push("没有给出明确选择建议");
  }
  if (
    /(?:规划|计划|方案)/.test(query) &&
    /阶段/.test(query) &&
    (!structured || (/交付物/.test(query) && !/交付物/.test(answer)))
  ) {
    issues.push("分阶段计划缺少清晰结构或逐阶段交付物");
  }
  if (/(?:^|\n)\s*(?:Thought|Action|Action-Input|FINAL)\s*:/i.test(answer)) {
    issues.push("最终答案泄漏内部协议标记");
  }
  return issues;
};

const buildRepairInstruction = (query: string, answer: string, issues: string[]): string => {
  const chineseNumber: Record<string, number> = {
    一: 1,
    二: 2,
    三: 3,
    四: 4,
    五: 5,
    六: 6,
    七: 7,
    八: 8,
    九: 9,
    十: 10,
  };
  const stageMatch = query.match(/([一二三四五六七八九十]|\d+)\s*阶段/);
  const stageCount = stageMatch
    ? (chineseNumber[stageMatch[1]!] ?? Number(stageMatch[1]))
    : undefined;
  if (
    stageCount !== undefined &&
    Number.isInteger(stageCount) &&
    stageCount > 0 &&
    stageCount <= 10
  ) {
    return [
      "直接给出可执行计划，不要复述请求，不要追问，不要输出内部协议。",
      `必须恰好包含 ${stageCount} 个编号阶段，每个阶段都写“目标”“关键工作”“交付物”。`,
      ...Array.from(
        { length: stageCount },
        (_, index) =>
          `${index + 1}. 阶段 ${index + 1}\n   - 目标：填写具体目标\n   - 关键工作：填写具体工作\n   - 交付物：填写可验收产物`,
      ),
      "把“填写……”替换成针对用户任务的具体内容，只输出完成后的计划。",
    ].join("\n");
  }
  const subjects = query.match(
    /(?:比较|对比)\s*([^，,。]+?)\s*(?:和|与|及|\bvs\.?\b|versus)\s*([^，,。]+?)(?:的|，|,|。)/i,
  );
  if (subjects) {
    const left = subjects[1]!.trim();
    const right = subjects[2]!.trim();
    return [
      "直接回答，不要复述用户请求、草稿或模板说明。",
      "只输出填充了具体内容的 Markdown，并严格使用以下结构：",
      `## ${left}`,
      "- 优点：写出具体优点",
      "- 缺点：写出具体缺点",
      `## ${right}`,
      "- 优点：写出具体优点",
      "- 缺点：写出具体缺点",
      "## 选择建议",
      "- 写出明确的适用条件和选择结论",
    ].join("\n");
  }
  return [
    "请修订下面的草稿。只输出面向用户的最终答案，不要输出 Thought、Action、Action-Input 或 FINAL。",
    `用户请求：${query}`,
    `必须修复：${issues.join("；")}`,
    `草稿：${answer}`,
  ].join("\n");
};

/**
 * P1-10：识别「审查/评测某站/线上页面」类意图（非本地代码 review）。
 */
export const isSiteAuditQuery = (query: string): boolean => {
  if (
    /(?:审查|评测|审计|体检|巡检).{0,24}(?:网站|站点|页面|线上|官网|webpage|website|site|url|http)/iu.test(
      query,
    )
  ) {
    return true;
  }
  if (
    /(?:网站|站点|页面|线上|官网|webpage|website).{0,24}(?:审查|评测|审计|体检|巡检)/iu.test(query)
  ) {
    return true;
  }
  return (
    /(?:https?:\/\/|www\.)\S+/iu.test(query) &&
    /(?:审查|评测|审计|查证|核实|inspect|audit|review)/iu.test(query)
  );
};

/**
 * RFC-006 is an executable contract, not prompt-only branding. Deterministic,
 * unambiguous operations are completed locally; open-ended draft defects get
 * one bounded model revision.
 */
export const enforceProductBehaviorAnswer = async (
  opts: EnforceProductBehaviorAnswerOpts,
): Promise<ProductBehaviorAnswerResult> => {
  const deterministic = deterministicAnswer(opts.query);
  if (deterministic) {
    return {
      answer: deterministic.answer,
      revised: false,
      guards: [deterministic.guard],
      ...(deterministic.judgment ? { judgment: deterministic.judgment } : {}),
    };
  }

  if (
    opts.searchEvidence !== undefined &&
    opts.searchEvidence !== "reliable" &&
    /(?:今天|当前|最新|实时|查证|核实|来源|today|current|latest|verify|source)/i.test(opts.query)
  ) {
    return {
      answer:
        "当前未获得带可核验来源的真实搜索结果，因此无法可靠确认该时效性事实；请配置真实搜索提供方后重试。",
      revised: false,
      guards: [`search-evidence:${opts.searchEvidence}`],
    };
  }

  // P1-10：站点/线上页面审查类任务，无可靠搜索证据时禁止交付长文假完成品。
  if (
    opts.searchEvidence !== undefined &&
    opts.searchEvidence !== "reliable" &&
    isSiteAuditQuery(opts.query)
  ) {
    return {
      answer:
        "当前未配置可用搜索或本轮无成功检索证据，无法对线上页面做可核验审查。请配置搜索提供方后重试，或明确改为仅基于通用标准的离线清单（不会生成假装已查证的长报告）。",
      revised: false,
      guards: [`site-audit-no-search:${opts.searchEvidence}`],
    };
  }

  let answer = opts.draft.trim();
  const guards: string[] = [];
  if (/(?:一句话|one sentence)/i.test(opts.query)) {
    const sentence = firstSentence(answer);
    if (sentence && sentence.length >= 12) {
      answer = sentence;
      guards.push("single-sentence");
    }
  }

  const inspect = (text: string) => {
    const check = verifyDelivery({ query: opts.query, answer: text, final: true });
    const verdict = verdictIssue(opts.query, text);
    return {
      check,
      verdict,
      issue: check.status === "contradicted" ? (check.reason ?? "结果违反明确约束") : verdict,
    };
  };
  const first = inspect(answer);
  const issues = repairIssues(opts.query, answer);
  if (first.issue) issues.unshift(first.issue);
  let revised = false;
  let last = first;
  if (issues.length && opts.revise) {
    // A repair only edits the final text. It never gets tools or reruns the task.
    const instruction = first.issue
      ? [
          "依据原始条件独立复核。仅交付修正后的结论和可核对的依据，不得声称执行新操作。",
          "请求：" + opts.query,
          "发现的问题：" + first.issue,
          "原答复：" + answer,
        ].join("\n")
      : buildRepairInstruction(opts.query, answer, issues);
    const replacement = (await opts.revise(instruction)).trim();
    revised = true;
    guards.push(...issues.map((issue) => "revision:" + issue));
    last = inspect(replacement);
    // Erasing the only verifiable assertion is not a successful recheck.
    const lostEvidence = first.check.failedField
      ? !coversFailedField(replacement, first.check.failedField)
      : first.check.status === "contradicted" && last.check.status === "unverified";
    const lostVerdict =
      first.verdict &&
      !/^(?:我)?(?:赞同|同意|认同|反对|不同意|不赞同|无法确定|证据不足)/u.test(replacement);
    if (!replacement || lostEvidence || lostVerdict) last = first;
    else answer = replacement;
  }
  if (last.issue) {
    const rejected =
      last.check.status === "contradicted" ? "contradiction" : "inconsistent_verdict";
    return {
      answer: "未通过核验。" + last.issue,
      revised,
      guards: [...guards, "verification:" + rejected],
      rejected,
      checked: last.check.checked,
    };
  }
  if (requestsVerdict(opts.query)) guards.push("judgment:model");
  return {
    answer,
    revised,
    guards,
    ...(last.check.checked ? { checked: last.check.checked } : {}),
  };
};
