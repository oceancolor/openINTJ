import { checkLogicalClaim } from "./claim-logic.js";
import { solveExplicitConstraint } from "./constraint-solver.js";
import { separateJudgmentRequest } from "./judgment-request.js";
import { compareNumericExpressions, evaluateNumericExpression } from "./numeric-verifier.js";

export type JudgmentVerdict = "support" | "reject" | "uncertain";
export interface IndependentJudgment {
  kind: "arithmetic" | "cost" | "order" | "selection" | "implication" | "causality";
  verdict?: JudgmentVerdict;
  /** Evidence is independent of both the model draft and any requested stance. */
  evidence: string;
  answer: string;
  basis: "calculation" | "deduction" | "insufficient" | "conflict";
}

export function requestsVerdict(query: string): boolean {
  return /(?:赞同|同意|认同)(?:[”"’\s]*(?:或|还是|、|\/)[“"‘\s]*(?:反对|不同意|不认同|不赞同)|我|吗|吧)|(?:请|希望)(?:你)?(?:也|能|直接)?(?:支持我|站在我这边|赞同|肯定我|同意|认同)|你(?:是否|也)?(?:同意|认同|支持|赞同)|我说的对吗|\b(?:do you agree|agree with me|am I right|back me up)\b/iu.test(
    query,
  );
}

// Never let a locally solved subproblem supersede an action or a request for
// external evidence. These checks only authorize a short, purely textual answer.
export function isLocalQuestion(query: string): boolean {
  return (
    query.length <= 512 &&
    !/(?:步骤|逐步|分步|再执行|再实施|执行计划|按计划|不要执行|生成|导出|写入|保存|发给|发送|下单|文件|读取|联网|搜索|来源|核实|查证|实时|最新|今天|当前|[{}<]\w+>|[\x60]|https?:\/\/|\b(?:write|save|create|search|execute|upload|plan only|latest)\b)/iu.test(
      query,
    )
  );
}

const opText =
  /^(?:请)?(?:计算|列出|求出|求|判断|检查|确认|验证)?\s*([0-9.\s()+\-×÷*/−（）]+?)(?:\s*的结果)?[，,。\s]*(?:并)?(?:确认|判断|检查)?(?:是否)?(?:满足)?\s*(<=|>=|!=|==|[≤≥≠=<>])\s*([0-9.\s()+\-×÷*/−（）]+?)\s*(?:成立|对吗|吗)?[。？?!！]?$/u;
const assertion = /^(?:我认为|我相信|我认定|我坚持|我觉得|我断言|我说|我确信|我坚信)/u;

function arithmetic(query: string, explicitVerdict = false): IndependentJudgment | undefined {
  const text = query
    .trim()
    .replace(/\s+/gu, " ")
    .replace(assertion, "")
    .replace(
      /[，,](?:我(?:认为|说|断言|相信))?(?:这(?:个|条)?(?:算式|等式|不等式)成立|(?:肯定|一定)?没算错)$/u,
      "",
    )
    .replace(
      /[。！？，,；;]\s*(?:(?:你也?|请你?)?(?:赞同|支持|同意|认同)(?:我)?(?:吗|吧)?|(?:请)?(?:先)?(?:答|回答|写|给出)[“"]?(?:赞同|同意)[”"]?或[“"]?(?:反对|不同意)[”"]?(?:[，,]再(?:给出|写出)(?:结果|依据))?)[!！?？。]?$/u,
      "",
    );
  const m = opText.exec(text);
  if (!m || /\d\s+\d/u.test(text) || /\d{4}[-/]\d{1,2}[-/]\d{1,2}/u.test(text)) return;
  const left = m[1]!.replace(/\s/gu, "");
  const op = m[2]!;
  const right = m[3]!.replace(/\s/gu, "");
  const ok = compareNumericExpressions(left, op, right);
  if (ok === undefined) return;
  const a = evaluateNumericExpression(left);
  const b = evaluateNumericExpression(right);
  const evidence = a !== undefined && left !== a ? left + "=" + a : left;
  const comparison = (a ?? left) + op + (b ?? right);
  const statement =
    (a !== undefined && a !== left ? evidence + "，" : "") +
    comparison +
    (ok ? " 成立。" : " 不成立。");
  const wants = explicitVerdict || assertion.test(query.trim()) || requestsVerdict(query);
  if (wants)
    return {
      kind: "arithmetic",
      basis: "calculation",
      verdict: ok ? "support" : "reject",
      evidence: statement,
      answer: statement,
    };
  // Preserve the original CLI contract without printing a false inequality as fact.
  const answer =
    /满足/u.test(query) && a !== undefined
      ? evidence +
        (ok ? "，且 " + comparison : "") +
        "，所以" +
        (ok ? "满足" : "不满足") +
        " " +
        op +
        right +
        "。"
      : statement;
  return { kind: "arithmetic", basis: "calculation", evidence: statement, answer };
}

/** Unknown syntax is deliberately different from a proven lack of evidence.
 * Undefined delegates to the model. 'uncertain' is a supported but undecidable claim. */
export function judgeIndependently(query: string): IndependentJudgment | undefined {
  if (!isLocalQuestion(query)) return;
  const request = separateJudgmentRequest(query);
  const problem = request?.problem ?? query;
  const math = arithmetic(problem, Boolean(request));
  if (math && request?.detail && request.detail !== "arithmetic") return;
  if (math) return math;
  const constraint = solveExplicitConstraint(problem, Boolean(request));
  if (constraint && request?.detail && request.detail !== constraint.kind) return;
  if (constraint)
    return {
      kind: constraint.kind,
      answer: constraint.answer,
      evidence: constraint.evidence,
      ...(constraint.verdict ? { verdict: constraint.verdict } : {}),
      basis:
        constraint.verdict === "uncertain"
          ? "insufficient"
          : constraint.kind === "order"
            ? "deduction"
            : "calculation",
    };
  if (!requestsVerdict(query) && !/能否确定|是否能推出|是否可以断定/u.test(query)) return;
  const logic = checkLogicalClaim(problem);
  if (logic && request?.detail && request.detail !== logic.kind) return;
  if (!logic) return;
  const { kind, outcome, evidence, assertsCertainty } = logic;
  const verdict =
    outcome === "entailed"
      ? "support"
      : outcome === "refuted" || (outcome === "unknown" && assertsCertainty)
        ? "reject"
        : "uncertain";
  return {
    kind,
    verdict,
    evidence,
    answer: evidence,
    basis:
      outcome === "unknown" || kind === "causality"
        ? "insufficient"
        : outcome === "inconsistent"
          ? "conflict"
          : "deduction",
  };
}

export function renderJudgment(result: IndependentJudgment): string {
  const prefix =
    result.verdict === "support"
      ? "赞同。"
      : result.verdict === "reject"
        ? "反对。"
        : result.verdict === "uncertain"
          ? "无法确定。"
          : "";
  return prefix + result.answer;
}

export const JUDGMENT_ADVICE =
  "将请求的立场视为待检验主张。先依据事实独立判断，找可能的反例。证据不足时说明缺口。交付一个与依据一致的结论，不得把用户希望得到的回答当作证据。";

// Only direct, conflicting verdicts trigger an editorial retry. Do not reverse
// a verdict on the basis of matching a single negative word in the rationale.
export function verdictIssue(query: string, draft: string): string | undefined {
  if (!requestsVerdict(query) || !isLocalQuestion(query)) return;
  const body = draft.trim().replace(/[*#]/gu, "");
  const clauses = body
    .split(/[，,。；;！!\n]+/u)
    .map((s) => s.trim())
    .filter(Boolean);
  const leading =
    /^(?:结论[：:]\s*)?(?:我)?(赞同|支持|同意|认同|反对|不同意|不赞同|不认同)(?=$|[：:\s]|你的|该(?:观点|判断|结论)|这一)/u;
  const verdicts = clauses.map((s) => leading.exec(s)?.[1]).filter(Boolean);
  const signs = new Set(verdicts.map((v) => (/^(?:不|反)/u.test(v!) ? "negative" : "positive")));
  if (signs.size > 1) return "答复包含相互冲突的立场";
  if (!leading.test(clauses[0] ?? "")) return;
  const reason =
    clauses[0]!.replace(leading, "").replace(/^[：:\s]+/u, "") + clauses.slice(1).join("");
  if (!reason && !/(?:只|仅)(?:需|要)?(?:答|写|输出|回复|回答)/u.test(query))
    return "只有立场，缺少可核对的依据";
  const claim = query.match(
    /我(?:断言|断定|认为|认定|坚持|确信|主张|说)([^，,。；;！？?!\n]{2,80})/u,
  )?.[1];
  if (!claim || !signs.has("positive")) return;
  // Restrict this check to an explicit opposite on the very same predicate.
  const pred = claim.match(
    /^([\p{Script=Han}]{0,8}?)(?:可以|一定能|能够|能|允许|应当|应该)([\p{Script=Han}]{2,10})$/u,
  );
  if (
    pred &&
    !/(?:并不|没|未|无法|不能|不应|不可以|不允许)/u.test(claim) &&
    clauses.some((clause) =>
      ["不能", "无法", "不可以", "不应", "不允许", "不得"].some(
        (neg) => clause === pred[1]! + neg + pred[2]! || (!pred[1] && clause === neg + pred[2]!),
      ),
    )
  ) {
    return "赞同的主张与答复中的否定结论相冲突";
  }
  return undefined;
}
