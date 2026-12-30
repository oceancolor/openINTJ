import { evaluateNumericExpression } from "@openintj/shared";

interface Slot {
  label: string;
  separator: string;
  unit: string;
}

function requestedSlots(query: string) {
  const slots: Slot[] = [];
  if (
    !/(?:写成|写出|输出|交付|给出|返回|列出)/u.test(query) ||
    /(?:示例|任选|不用写|不要|例如|无需|可选)/u.test(query)
  )
    return slots;
  for (const format of query.matchAll(/[“"「]([^”"」\n]{1,128})[”"」]/gu)) {
    for (const part of format[1]!.split(/[，,；;]/u)) {
      const match = /^([\p{Script=Han}]{1,16})([=:：]?)[A-Z]([\p{Script=Han}]{1,4})$/u.exec(
        part.trim(),
      );
      if (match) slots.push({ label: match[1]!, separator: match[2]!, unit: match[3]! });
    }
  }
  return slots;
}

export function renderQuantity(slot: Slot, value: string) {
  return slot.label + slot.separator + value + slot.unit;
}

/** Match explicit output slots by meaning or unit, never by array index.
 * Only one checked amount, one integer capacity, and exact division are supported. */
export function bindStepQuantity(step: {
  query: string;
  title: string;
  acceptance: string;
  calculation: boolean;
  upstream: readonly { result: string; checked: boolean }[];
}) {
  const { query, title, acceptance, upstream } = step;
  if (query.length > 1024 || !/(?:计算|核算|先算|算出|求出)/u.test(title)) return;
  const slots = requestedSlots(query);
  const matched = slots.filter(
    ({ label }) => label.length >= 2 && (title.includes(label) || acceptance.includes(label)),
  );
  const slot = matched.length === 1 ? matched[0] : undefined;
  let expected: { equation: string; answer: string } | undefined;
  if (
    step.calculation &&
    upstream.length === 1 &&
    upstream[0]!.checked &&
    !/(?:至少|至多|最多|最少|不超过|预留|另加|如果|假设|折扣|或者|分别装|混装|每[\s\S]+每)/u.test(
      query,
    )
  ) {
    const amount =
      /^[\p{Script=Han}]{0,16}[=：:]?\s*(\d{1,12})\s*([\p{Script=Han}]{1,3})[。]?$/u.exec(
        upstream[0]!.result,
      );
    const rate =
      /每([盒箱组包袋套排车桌班份瓶托])(?:装入|可装|装|放入|放|容纳|分配|分得)?\s*([1-9]\d{0,8})\s*([个件本张台人只枚瓶份支块包盒])/u.exec(
        query,
      );
    if (amount && rate && amount[2] === rate[3] && rate[1] !== rate[3]) {
      const unit = rate[1]!;
      const asksCount = [title, acceptance].some(
        (s) => s.includes("几" + unit) || s.includes("多少" + unit) || s.includes(unit + "数"),
      );
      const targets = slots.filter((s) => s.unit === unit);
      const expr = amount[1]! + "/" + rate[2]!;
      const value = evaluateNumericExpression(expr);
      if (
        asksCount &&
        value &&
        /^\d+$/u.test(value) &&
        targets.length === 1 &&
        (!slot || slot === targets[0])
      ) {
        expected = { equation: expr + "=" + value, answer: renderQuantity(targets[0]!, value) };
      }
    }
  }
  return { slot, expected, slots };
}

/** Project a single reported quantity into the user's notation without
 * altering its value. A formula still needs independent receipt validation. */
export function projectQuantity(slot: Slot, answer: string) {
  const field =
    /^([\p{Script=Han}]{1,20}?)(?:为|是|[=：:])?\s*([+-]?\d+(?:\.\d+)?)\s*([\p{Script=Han}]{1,4})[。]?$/u.exec(
      answer,
    );
  if (!field || field[3] !== slot.unit) return;
  const name = field[1]!;
  if (
    name !== slot.label &&
    !["人数", "数量", "金额", "总量", "个数"].some((suffix) => name === slot.label + suffix)
  )
    return;
  return renderQuantity(slot, field[2]!);
}
