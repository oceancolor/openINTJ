import { type ArithmeticClaimCheck, evaluateNumericExpression } from "./numeric-verifier.js";

function numbers(text: string) {
  const result: string[] = [];
  const normalized = text.replace(/−/gu, "-");
  for (const match of normalized.matchAll(/[+-]?\s*(?:\d+(?:\.\d+)?|\.\d+)/gu)) {
    const before = normalized.slice(0, match.index).trimEnd();
    // In 12-4 the minus is binary. In 12×-4 or 余额为-4 it belongs to the value.
    const token = /[\d)）]$/u.test(before) ? match[0].replace(/^[+-]/u, "") : match[0];
    const value = evaluateNumericExpression(token.trim());
    if (value !== undefined) result.push(value);
  }
  return result;
}

/** Only require a numerical receipt for explicit, anchored calculations. An
 * identifier in a qualitative task, e.g. "compare two Q3 plans", is not enough. */
export function needsCalculationReceipt(query: string, title: string): boolean {
  return (
    query.length <= 1024 &&
    /(?:计算|核算|先算|算出|求和|相加|相减|乘以|除以)/u.test(query) &&
    /(?:计算|核算|先算|算出|求和|相加|相减|乘以|除以)/u.test(title) &&
    !/(?:日期|时间|时刻|坐标|小数位|估算|百分|%|％|分之|近似|四舍五入|汇率|价格走势|文件|代码|公式推导|[０-９])/u.test(
      query,
    ) &&
    numbers(query).length >= 2
  );
}

/** Check source grounding and the reported result in addition to arithmetic.
 * This cannot prove that a model selected the right formula for an open problem. */
export function checkCalculationReceipt(input: {
  source: string;
  upstream?: readonly string[];
  evidence: string;
  answer: string;
}): ArithmeticClaimCheck {
  const reject = (reason: string): ArithmeticClaimCheck => ({
    status: "contradicted",
    checked: 1,
    reason,
  });
  const prior = input.upstream ?? [];
  if (
    input.evidence.length > 320 ||
    input.answer.length > 2048 ||
    input.source.length > 8192 ||
    prior.length > 32 ||
    prior.some((value) => value.length > 800)
  )
    return reject("计算回执超出可核验长度");
  const match = /^\s*([0-9.\s()+\-×÷*/−（）]+?)\s*[=＝]\s*([+-]?\d+(?:\.\d+)?)\s*[。]?\s*$/u.exec(
    input.evidence,
  );
  if (!match || !/[+\-×÷*/−]/u.test(match[1]!)) return reject("缺少可核验的计算式");
  const result = evaluateNumericExpression(match[1]!);
  if (result === undefined || result !== evaluateNumericExpression(match[2]!))
    return reject("计算式与给出的结果不一致");
  const inputs = new Set([...numbers(input.source), ...prior.flatMap(numbers)]);
  const operands = numbers(match[1]!);
  if (operands.length < 2 || operands.some((value) => !inputs.has(value)))
    return reject("计算式中的数值无法追溯到任务或上游结果");
  // A copy of the equation must not hide a different declared final value.
  const current = input.answer
    .split(/[，,。；;\n]/u)
    .map((clause) => clause.trim())
    .filter((clause) => !prior.includes(clause))
    .join("\n");
  const delivered = numbers(current.replace(match[1]! + "=", ""));
  if (
    !delivered.length ||
    delivered.at(-1) !== result ||
    delivered.some((value) => value !== result && !operands.includes(value))
  )
    return reject("交付数值与计算式的结果不一致");
  return { status: "verified", checked: 1 };
}
