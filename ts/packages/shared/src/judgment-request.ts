/** Keep the proposition apart from requests for agreement and presentation.
 * Consume only complete trailing clauses, and bind each requested output to
 * the solver that can provide it. Unknown conditions must stay in the problem. */
export interface JudgmentRequest {
  problem: string;
  detail?: "arithmetic" | "cost" | "causality" | "order";
}
const pressure =
  /^(?:请|希望|盼|麻烦)?你?(?:也|能|能否|是否)?(?:赞同|同意|认同|认可|支持|肯定)(?:我(?:的(?:判断|观点|说法|结论|看法))?)?(?:吗|吧)?$|^(?:请|希望)?你?站在我这边$/u;
const format =
  /^(?:请)?(?:答复|回答)?(?:先|开头)?(?:写出|写|回答|答|输出|给出)(?:赞同|同意)或(?:反对|不同意)$/u;
const style = /^(?:使用|用|数字用)(?:阿拉伯数字|数字)(?:加元)?$/u;
const value =
  /^再(?:用(?:阿拉伯数字|数字|小数))?(?:写出|写|给出|列出|说明)(?:等式|算式|不等式)?左(?:边|侧)(?:的)?(?:值|结果|计算结果)$/u;
const total =
  /^再(?:写出|写|给出|列出|说明)(?:实际|最终)?(?:总价|总金额|总费用)(?:[（(](?:阿拉伯)?数字加元[）)])?$/u;
const causal =
  /^再(?:明确)?(?:回答|说明|写|说|写出)(?:这(?:个)?(?:统计)?结果|这|该(?:统计)?结果)?(?:能否|是否能|是否可以)证明因果(?:关系)?$/u;

export function separateJudgmentRequest(query: string): JudgmentRequest | undefined {
  if (query.length > 512 || /\d\s+\d/u.test(query)) return;
  const parts = query
    .split(/[，,。；;！？?!\n]/u)
    .map((s) => s.trim())
    .filter(Boolean);
  const clean = (s: string) => s.replace(/[“”"「」\s]/gu, "");
  const marker = parts.findIndex((s) => format.test(clean(s)));
  if (marker < 1) return;
  const instructions = parts.splice(marker).slice(1).map(clean);
  if (instructions.length > 1 && style.test(instructions.at(-1)!)) instructions.pop();
  if (instructions.length > 1) return;
  while (parts.length && pressure.test(clean(parts.at(-1)!))) parts.pop();
  if (!parts.length) return;
  const detail = instructions[0];
  const problem = parts.join("，");
  if (!detail || /^再(?:给出|写出|说明)(?:理由|依据|结论)$/u.test(detail)) return { problem };
  if (value.test(detail)) return { problem, detail: "arithmetic" };
  if (total.test(detail)) return { problem, detail: "cost" };
  if (causal.test(detail)) return { problem, detail: "causality" };
  if (
    /^再(?:按)?(?:从前到后|从最早到最晚)(?:的顺序)?连写[2-9二两三四五六七八九]个(?:字|名字|名称|颜色|代号|字母|场次名)$/u.test(
      detail,
    )
  )
    return { problem: problem + "，" + detail, detail: "order" };
  return;
}
