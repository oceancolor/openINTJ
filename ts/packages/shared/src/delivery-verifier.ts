import { solveExplicitConstraint } from "./constraint-solver.js";
import {
  type ArithmeticClaimCheck,
  compareNumericExpressions,
  verifyArithmeticClaims,
} from "./numeric-verifier.js";

export interface DeliveryVerificationInput {
  query: string;
  answer: string;
  evidence?: string;
  acceptance?: string;
  /** Only explicit user-requested fields may cross a dependency edge. */
  inherited?: readonly DeliveryField[];
  /** Only an assembled final delivery must cover all requested fields. */
  final?: boolean;
}

export type DeliveryField = { label: string; unit: string; value: string };
type Field = DeliveryField;
type Limit = Field & { operator: string };

const unknown = (): ArithmeticClaimCheck => ({ status: "unverified", checked: 0 });
const key = ({ label, unit }: Pick<Field, "label" | "unit">) =>
  label.replace(/^(?:最终|本次|当前|实际)(?=总价|费用|成本|总金额|总数|总工时)/u, "") + "/" + unit;
const normalize = (text: string) =>
  text
    .replace(/[０-９Ａ-Ｚ＋－＜＞＝．％]/gu, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0))
    .replace(/−/gu, "-");

// Only handle short declarative answers. Alternative quotations, reports and
// conditions may describe several different scenarios under the same label.
const context =
  /(?:示例|举例|例如|比如|反例|假设|如果|假如|若是|若有|若为|引用|原文|摘录|转述|复述|原样|日志|工具(?:返回|输出|结果|摘录)|历史|此前|原先|原价|之前|上次|上一版|原方案|旧方案|比价|报价单|比较|对比|备选|(?:方案|报价)\s*(?:[甲乙丙丁一二三四A-D]|\d+(?=[：:、]))|[甲乙丙丁A-D]\s*(?:方案|报价)|\b(?:example|quote|compare|previously|hypothetical)\b|^\s*>|\x60|~~~|<code\b)/imu;
const clauses = (text: string) =>
  text
    .split(/[，,。；;！!\n]/u)
    .map((part) => part.trim().replace(/\.$/u, ""))
    .filter((part) => part && part.length <= 128 && !/\d\s+\d/u.test(part))
    .map((part) => part.replace(/[ \t]/gu, ""));

// All patterns are static. Labels extracted from a request are data, never regexes.
const names = "([\\p{Script=Han}A-Za-z][\\p{Script=Han}A-Za-z_]{0,15}?)";
const amount = "([+-]?\\d{1,24}(?:\\.\\d{1,16})?)";
const units =
  "(元|万元|美元|港元|欧元|%|个|件|台|份|条|项|张|箱|盒|包|本|组|页|字|次|人|人次|天|工作日|周|月|年|小时|分钟|秒|毫秒|升|毫升|克|千克|公斤|吨|米|厘米|毫米|千米|公里|平方米|度|MB|GB|ms|kg|km|mL|L)";
const fieldPattern = new RegExp("^" + names + "(?:为|是|[:：=])?" + amount + units + "$", "u");
const placeholder = new RegExp("^" + names + "=([A-Z])" + units + "$", "u");
const operators: Record<string, string> = {
  "<=": "不得超过|不能超过|不得高于|不超过|不高于|不大于|至多|最多|上限为?|<=|≤",
  ">=": "不得少于|不得低于|不能低于|不少于|不低于|不小于|至少|最少|下限为?|>=|≥",
  "<": "小于|低于|少于|<",
  ">": "大于|高于|多于|>",
  "=": "必须为|须为|应为|恰为|恰好为|必须等于|须等于|等于|==",
};
const constraints = Object.entries(operators).map(([operator, phrases]) => ({
  operator,
  pattern: new RegExp(
    "^" + names + "(?:必须|应当|须|需|应)?(?:" + phrases + ")" + amount + units + "$",
    "u",
  ),
}));

function limits(text: string, acceptance = false): Limit[] {
  if (context.test(text)) return [];
  const results: Limit[] = [];
  for (const clause of clauses(text)) {
    const body = clause.replace(/^(?:请)?(?:确保|保证|要求|验收标准|约束|限制|必须)[:：]?/u, "");
    if ((acceptance || body !== clause) && body.includes("=")) {
      const exact = fieldPattern.exec(body);
      if (exact) {
        results.push({ label: exact[1]!, value: exact[2]!, unit: exact[3]!, operator: "=" });
        continue;
      }
    }
    for (const { operator, pattern } of constraints) {
      const match = pattern.exec(body);
      if (!match) continue;
      results.push({ label: match[1]!, value: match[2]!, unit: match[3]!, operator });
      break;
    }
  }
  return results;
}

function fields(text: string): Field[] {
  const results: Field[] = [];
  for (const clause of clauses(text)) {
    const match = fieldPattern.exec(clause);
    if (match) results.push({ label: match[1]!, value: match[2]!, unit: match[3]! });
  }
  return results;
}

function requestedFields(query: string): Field[] {
  if (
    !/(?:按|用|以)(?:以下|如下|指定)?(?:格式)?\s*[“"「]|(?:输出格式|交付格式|写成|交付|输出|返回|给出|列出|写为|写出)/u.test(
      query,
    ) ||
    /(?:无需|不必|不要|不要求|不限|可选|或者|任选|含义|什么意思)/u.test(query)
  )
    return [];
  const result: Field[] = [];
  const formats = Array.from(query.matchAll(/[“"「]([^”"」\n]{1,128})[”"」]/gu), (m) => m[1]!);
  const bare = /(?:按|用|以)([^。；;\n“"「]{1,96}?)(?:交付|输出|返回|给出|作答)/u.exec(query);
  if (bare) formats.push(bare[1]!);
  for (const format of formats) {
    for (const part of clauses(format)) {
      const match = placeholder.exec(part);
      if (match) result.push({ label: match[1]!, value: match[2]!, unit: match[3]! });
    }
  }
  return result;
}

type FieldName = Pick<Field, "label" | "unit">;
export type DeliveryCheck = ArithmeticClaimCheck & { failedField?: FieldName };

/** Compare the intersection of exact bounds, including strict endpoints.
 * Different fields and currencies are unrelated. Never use a model-proposed
 * threshold as a replacement for the user's limit. */
export function planLimitConflict(query: string, acceptance = ""): string | undefined {
  if (query.length > 4096 || acceptance.length > 4096) return;
  const user = limits(normalize(query));
  const proposed = limits(normalize(acceptance), true);
  const intervals = new Map<string, { lower?: Limit; upper?: Limit }>();
  for (const bound of [...user, ...proposed]) {
    const name = key(bound);
    const interval = intervals.get(name) ?? {};
    if (
      ["=", ">", ">="].includes(bound.operator) &&
      (!interval.lower ||
        compareNumericExpressions(
          bound.value,
          bound.operator === ">" ? ">=" : ">",
          interval.lower.value,
        ))
    )
      interval.lower = bound;
    if (
      ["=", "<", "<="].includes(bound.operator) &&
      (!interval.upper ||
        compareNumericExpressions(
          bound.value,
          bound.operator === "<" ? "<=" : "<",
          interval.upper.value,
        ))
    )
      interval.upper = bound;
    intervals.set(name, interval);
    const { lower, upper } = interval;
    if (lower && upper) {
      const strict = lower.operator === ">" || upper.operator === "<";
      if (compareNumericExpressions(lower.value, strict ? "<" : "<=", upper.value) === false)
        return (
          lower.label +
          "的下限 " +
          lower.operator +
          lower.value +
          lower.unit +
          " 与上限 " +
          upper.operator +
          upper.value +
          upper.unit +
          " 冲突"
        );
    }
  }
  return undefined;
}

export function deliveryFields(query: string, answer: string): DeliveryField[] {
  if (
    query.length > 4096 ||
    answer.length > 4096 ||
    context.test(query) ||
    context.test(answer) ||
    /\d,\d{3}\b/u.test(answer)
  )
    return [];
  const wanted = new Set(requestedFields(normalize(query)).map(key));
  return fields(normalize(answer)).filter((field) => wanted.has(key(field)));
}

/** Collapse diamond-shaped dependencies. Do not pick a winner when two
 * accepted branches disagree on the same named output. */
export function mergeDeliveryFields(values: readonly DeliveryField[]) {
  const seen = new Map<string, DeliveryField>();
  for (const field of values) {
    const previous = seen.get(key(field));
    if (previous && compareNumericExpressions(previous.value, "=", field.value) === false)
      return { fields: [], conflict: field };
    seen.set(key(field), field);
  }
  return { fields: [...seen.values()] };
}

/** A revision must address the field that failed, even if another check passes. */
export function coversFailedField(answer: string, field: FieldName): boolean {
  if (answer.length > 4096 || context.test(answer) || /\d,\d{3}\b/u.test(answer)) return false;
  return fields(normalize(answer)).some((item) => key(item) === key(field));
}

/** Check only observable claims. Field presence and self-reported completion are not proof. */
export function verifyDelivery(input: DeliveryVerificationInput): DeliveryCheck {
  const { query, answer, evidence = "", acceptance = "", final = false } = input;
  if ([query, answer, evidence, acceptance].some((v) => v.length > 4096)) return unknown();
  const delivery = normalize(answer).replace(
    /^s\d+ .* · (?:完成|跳过|失败|阻塞|需要重规划)$/gmu,
    "",
  );
  if (context.test(query) || context.test(delivery) || /\d,\d{3}\b/u.test(delivery))
    return unknown();
  const support = context.test(evidence) ? "" : normalize(evidence);
  let checked = 0;
  const fail = (field: FieldName, reason: string): DeliveryCheck => ({
    status: "contradicted",
    checked: checked + 1,
    failedField: { label: field.label, unit: field.unit },
    reason,
  });
  for (const text of [delivery, support]) {
    if (!text) continue;
    const arithmetic = verifyArithmeticClaims(text);
    checked += arithmetic.checked;
    if (arithmetic.status === "contradicted") return { ...arithmetic, checked };
  }
  const request = normalize(query);
  const outputs = fields(delivery);
  const seen = new Map<string, Field>((input.inherited ?? []).map((field) => [key(field), field]));
  for (const field of [...outputs, ...fields(support)]) {
    const prior = seen.get(key(field));
    if (prior && compareNumericExpressions(prior.value, "=", field.value) === false) {
      return fail(
        field,
        field.label +
          "的数值冲突，分别为" +
          prior.value +
          field.unit +
          "和" +
          field.value +
          field.unit +
          "。",
      );
    }
    seen.set(key(field), field);
  }
  const byName = new Map(outputs.map((field) => [key(field), field]));
  // The task graph must still execute. Strip the orchestration prefix only
  // when deriving independent reference values for a completed deliverable.
  const problem = request.replace(
    /^(?:请)?(?:先规划再执行|按计划执行|逐步执行)[，,。；;：:\s]*/u,
    "",
  );
  const expected = solveExplicitConstraint(problem)?.fields ?? [];
  for (const field of expected) {
    const reported = byName.get(key(field));
    if (!reported) {
      if (final) return fail(field, "没有交付可核对的" + field.label + "。");
      continue;
    }
    if (compareNumericExpressions(reported.value, "=", field.value) === false)
      return fail(
        field,
        "按原始条件计算，" + field.label + "应为" + field.value + field.unit + "。",
      );
    checked++;
  }
  for (const limit of [...limits(request), ...limits(normalize(acceptance), true)]) {
    const reported = byName.get(key(limit));
    if (!reported) continue;
    const holds = compareNumericExpressions(reported.value, limit.operator, limit.value);
    if (holds === false) {
      return fail(
        limit,
        limit.label +
          "为" +
          reported.value +
          limit.unit +
          "，不满足 " +
          limit.operator +
          " " +
          limit.value +
          limit.unit +
          "。",
      );
    }
    if (holds) checked++;
  }
  if (final) {
    for (const required of requestedFields(request)) {
      if (!byName.has(key(required)))
        return fail(
          required,
          "缺少明确要求的数值字段 " + required.label + "=" + required.value + required.unit + "。",
        );
    }
  }
  return checked ? { status: "verified", checked } : unknown();
}
