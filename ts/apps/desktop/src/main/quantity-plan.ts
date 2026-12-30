import { evaluateNumericExpression, verifyArithmeticClaims } from "@openintj/shared";
import type { ExplicitPlan } from "./explicit-plan.js";

interface Operation {
  title: string;
  label: string;
  kind: "remove" | "add" | "share";
  recipient?: string;
  apply: (amount: string) => string;
}
const integer = (s: string) =>
  /^\d+$/u.test(s) ? Number(s) : "零一二三四五六七八九十".indexOf(s.replace("两", "二"));

// Never round a ratio or silently change the base quantity of a percentage.
function fraction(text: string): string | undefined {
  const percent = /^(\d{1,3}(?:\.\d{1,4})?)[%％]$/u.exec(text);
  if (percent && Number(percent[1]) <= 100) return percent[1] + "/100";
  const pair = /^([一二两三四五六七八九十]|\d{1,4})分之([一二两三四五六七八九十]|\d{1,4})$/u.exec(
    text,
  );
  if (!pair) return;
  const d = integer(pair[1]!);
  const n = integer(pair[2]!);
  if (!d || n > d) return;
  return n + "/" + d;
}

function parseOperations(query: string) {
  if (query.length > 512 || /\d\s+\d/u.test(query)) return;
  const text = query.trim().replace(/\s+/gu, "");
  // Consume the complete request, including its output contract. Nothing
  // outside this small language can be removed as an incidental instruction.
  const body =
    /^(?:请)?(?:先规划再执行|按计划执行|分步执行)(?:(?:这道|以下|下面的)?(?:配货|库存|水量|分配|数量)?计算题?)?[，,。](?:(?:只做文字推算|只做纸面推算|不使用工具|不用工具|不操作实际设备)[，,。])*([\s\S]+)$/u.exec(
      text,
    )?.[1];
  if (!body) return;
  const parts = body.split(/[，,；;。]/u).filter(Boolean);
  const first =
    /^(?:仓库|水箱|水池|容器|库房)?(?:最初|起初|原来|原)?有(\d{1,12}(?:\.\d{1,4})?)(千克|毫升|公斤|件|本|个|张|份|升|克|吨|箱|盒|包)(?:水|液体|果汁|材料|货物|商品|物品|练习册|书|图书|教材|纸|卡片|产品|样品)?$/u.exec(
      parts.shift() ?? "",
    );
  if (!first) return;
  const initial = first[1]!;
  const unit = first[2]!;
  const continuous = /^(升|毫升|千克|公斤|克|吨)$/u.test(unit);
  if (!continuous && initial.includes(".")) return;
  const outputStart = parts.findIndex((part) =>
    /^(?:请)?(?:按顺序|依次)?(?:写出|给出|输出|交付|按)[“"「]/u.test(part),
  );
  if (outputStart < 2) return;
  const operations: Operation[] = [];
  for (const part of parts.slice(0, outputStart)) {
    if (/^(?:全部分完|恰好分完)$/u.test(part) && operations.at(-1)?.title === "平均分配") continue;
    if (operations.at(-1)?.kind === "share") return;
    if (
      /^(?:求|算出|计算)(?:排水后|补水后|变化后|剩下|扣除后)的(?:余量|总量|数量)$/u.test(part) &&
      operations.length
    )
      continue;
    const action = part.replace(/^(?:先|再|然后|接着)/u, "");
    const change =
      /^(拿出|取出|用掉|扣除|留出|排出|放掉|减少|增加|补入|加入|补充)(\d{1,12}(?:\.\d{1,4})?)(千克|毫升|公斤|件|本|个|张|份|升|克|吨|箱|盒|包)(?:留样|备用)?$/u.exec(
        action,
      );
    const ratio =
      /^(排出|放掉|取出|减少|增加|加入|补入|补充)(原有(?:水量|数量|量)?|这份余量|当前余量|剩余量|剩余水量|此时剩余量|当时剩余水量)的(.+)$/u.exec(
        action,
      );
    const divide =
      /^(?:把|将)?(?:剩下的|剩余的|其余的|余量|剩余数量)?(?:平均分给|平均分成|均分为|平分给)([1-9]\d{0,6})(个小组|组|人|份|个班|个部门)$/u.exec(
        action,
      );
    if (change && change[3] === unit) {
      if (!continuous && change[2]!.includes(".")) return;
      const op = /^(?:增加|补入|加入|补充)$/u.test(change[1]!) ? "+" : "-";
      operations.push({
        title: change[1]! + change[2] + unit,
        label: "",
        kind: op === "+" ? "add" : "remove",
        apply: (n) => n + op + change[2],
      });
    } else if (ratio && (operations.length === 0) === ratio[2]!.startsWith("原有")) {
      const scale = fraction(ratio[3]!);
      if (!scale) return;
      const op = /^(?:增加|加入|补入|补充)$/u.test(ratio[1]!) ? "+" : "-";
      operations.push({
        title: action,
        label: "",
        kind: op === "+" ? "add" : "remove",
        apply: (n) => n + op + n + "*" + scale,
      });
    } else if (divide) {
      operations.push({
        title: "平均分配",
        label: "",
        kind: "share",
        recipient: divide[2]!.replace(/^个小?/u, ""),
        apply: (n) => n + "/" + divide[1],
      });
    } else return;
    if (operations.length > 7) return;
  }
  if (operations.length < 2) return;
  const output = parts
    .slice(outputStart)
    .join("，")
    .replace(/(?:”[和、]“|」[和、]「|"[和、]")/gu, "，");
  const fmt =
    /^(?:请)?(?:按顺序|依次)?(?:写出|给出|输出|交付|按)[“"「]([^”"」]+)[”"」](?:(?:两项)?结果|交付|输出)?(?:，(?:数字|[A-Z])用阿拉伯数字)?$/u.exec(
      output,
    );
  const fields = fmt?.[1]?.split("，") ?? [];
  if (fields.length !== operations.length) return;
  if (output.includes("两项结果") && fields.length !== 2) return;
  const labels = new Set<string>();
  for (const [i, field] of fields.entries()) {
    const match = /^([\p{Script=Han}]{1,10})=[A-Z](.+)$/u.exec(field);
    if (!match || match[2] !== unit || labels.has(match[1]!)) return;
    const role = operations[i]!.kind;
    const allowed = {
      remove:
        /^(?:余量|剩余|剩余量|剩余数量|剩余总量|剩余水量|余数|余下|扣后数量|可用量|库存|结余)$/u,
      add: /^(?:合计|总量|补后总量|补后水量|补后余量|补后数量|总数|最终总量|库存|现有量|最终数量)$/u,
      share: /^每(?:组|人|份|小组|班|部门)(?:数量|所得|分得)?$/u,
    };
    if (!allowed[role].test(match[1]!)) return;
    if (
      role === "share" &&
      !match[1]!.replace(/^每小组/u, "每组").startsWith("每" + operations[i]!.recipient)
    )
      return;
    labels.add(match[1]!);
    operations[i]!.label = match[1]!;
  }
  return { initial, unit, operations, fields };
}

// The same bounded interpreter is used for planning, execution and recovery.
// A persisted task description can never introduce an operation.
export function quantityPlan(query: string) {
  const parsed = parseOperations(query);
  if (!parsed) return;
  const { initial, operations, unit } = parsed;
  const steps: ExplicitPlan["steps"] = [];
  const values: string[] = [];
  const compute = (index: number, prior?: string) => {
    const operation = operations[index];
    if (!operation || (index === 0 ? prior !== undefined : !prior || prior !== values[index - 1]))
      return;
    const base = index === 0 ? initial : prior!.split("=")[1]!.slice(0, -unit.length);
    const expression = operation.apply(base);
    const value = evaluateNumericExpression(expression);
    if (
      !value ||
      value.startsWith("-") ||
      (value.includes(".") && !/^(升|毫升|千克|公斤|克|吨)$/u.test(unit))
    )
      return;
    const evidence = expression + "=" + value;
    if (verifyArithmeticClaims(evidence).status !== "verified") return;
    return { answer: operation.label + "=" + value + unit, evidence };
  };
  for (const [i, operation] of operations.entries()) {
    const tested = compute(i, values[i - 1]);
    if (!tested) return;
    values.push(tested.answer);
    steps.push({
      id: "s" + (i + 1),
      title: operation.title + "，计算" + operation.label,
      acceptance: parsed.fields[i]!,
      verification: "text",
      dependencies: i ? ["s" + i] : [],
    });
  }
  const plan: ExplicitPlan = {
    goal: "依次计算" + operations.map((o) => o.label).join("、"),
    source: "plan-graph",
    steps,
  };
  return { plan, compute };
}
