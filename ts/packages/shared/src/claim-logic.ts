/** A literal is an opaque predicate or its negation, written "!predicate".
 * The caller supplies premises, never the requested conclusion as a premise. */
export interface ImplicationProblem {
  facts: readonly string[];
  implications: readonly (readonly [string, string])[];
  claim: string;
}

export type Entailment = "entailed" | "refuted" | "unknown" | "inconsistent";

const opposite = (s: string) => (s.startsWith("!") ? s.slice(1) : "!" + s);

// Finite propositional implications. Add the contrapositive, never the converse.
// An inconsistent premise set does not entail every possible conclusion.
export function checkImplications(problem: ImplicationProblem): Entailment {
  const { facts, implications, claim } = problem;
  if (facts.length > 64 || implications.length > 64) return "unknown";
  const labels = [claim, ...facts, ...implications.flat()];
  if (labels.some((s) => !/^!?[^!\s][^!\n]{0,79}$/u.test(s) || s.trim() !== s)) return "unknown";
  const edges = new Map<string, string[]>();
  const link = (a: string, b: string) => {
    const list = edges.get(a) ?? [];
    list.push(b);
    edges.set(a, list);
  };
  for (const [a, b] of implications) {
    link(a, b);
    link(opposite(b), opposite(a));
  }
  for (const fact of facts) link(opposite(fact), fact);
  const reaches = (start: string, target: string) => {
    const seen = new Set([start]);
    for (const literal of seen) {
      if (literal === target) return true;
      for (const next of edges.get(literal) ?? []) seen.add(next);
    }
    return false;
  };
  // Unit clauses and binary implications form a 2-SAT instance. Check even
  // disconnected components before asking what the premises entail.
  for (const name of new Set(labels.map((s) => s.replace(/^!/u, "")))) {
    if (reaches(name, "!" + name) && reaches("!" + name, name)) return "inconsistent";
  }
  if (reaches(opposite(claim), claim)) return "entailed";
  return reaches(claim, opposite(claim)) ? "refuted" : "unknown";
}

export interface LogicalCheck {
  kind: "implication" | "causality";
  claim: string;
  outcome: Entailment;
  evidence: string;
  /** Distinguish "P" from "the premises prove P". */
  assertsCertainty: boolean;
}

const predicate = (text: string) =>
  text
    .replace(/^(?:已经|已|了)/u, "")
    .replace(/^(?:并没有|没有|并未|未曾|并不|未|没|不)/u, "!")
    .replace(/^(有|装在|戴|涂|完成|通过|得到|获得|是|在)了/u, "$1")
    .replace(/了$/u, "");

const intro = /^(?:已知|只知道|仅知|仅知道|根据规则|规则是|已知条件为|规定)[：:]?/u;
const assertion =
  /^(?:我(?:认为|认定|觉得|断定|断言|坚持|确信|主张|猜测|判断|说)|所以|由此可知|能否确定|是否可以断定|是否能推出)[：:]?/u;
const opinion =
  /^(?:(?:请|希望)?你?(?:也|能|能否|是否)?(?:支持|同意|赞同|认同|肯定)(?:我(?:的(?:判断|观点|结论|说法))?)?(?:吗|吧)?|对吗|对不对|请站在我这边)$/u;

function rule(text: string): [string, string] | undefined {
  const literal = text.replace(intro, "");
  const forward =
    /^(?:所有|凡是|全部)(.{1,20}?)的(?:人|学生|成员|员工|物品|选手|用户|申请者|顾客|产品|对象)(?:都|均|一定)(.{1,24})$/u.exec(
      literal,
    ) ?? /^(?:只要|如果)(.{1,24}?)(?:那么|就)(.{1,24})$/u.exec(literal);
  const necessary = /^只有(.{1,24}?)才(?:能|可以|会)?(.{1,24})$/u.exec(literal);
  const pair = forward
    ? [forward[1]!, forward[2]!]
    : necessary
      ? [necessary[2]!, necessary[1]!]
      : null;
  if (
    !pair ||
    pair.some((s) => /[或且和与、]|并且|也许|可能|通常|大多|除非|不一定|只有|至少|仅有/u.test(s))
  )
    return;
  return [predicate(pair[0]!), predicate(pair[1]!)];
}

// Match a whole fact against the rule's vocabulary. A new subject or an
// unresolved pronoun cannot establish a conclusion about the previous one.
function instance(clause: string, labels: Set<string>) {
  const candidates: { subject: string; literal: string }[] = [];
  for (let i = 1; i <= Math.min(10, clause.length - 1); i++) {
    const subject = clause.slice(0, i);
    if (
      !/^[\p{Script=Han}a-zA-Z0-9]+$/u.test(subject) ||
      /(?:未|不|没|已|也|是|都|并|能|肯定|一定|必然|没有|已经|未曾|必定|必须)$/u.test(subject)
    )
      continue;
    const literal = predicate(clause.slice(i).replace(/^(?:一定|必然|肯定|必定|必须|也)/u, ""));
    if (labels.has(literal.replace(/^!/u, ""))) candidates.push({ subject, literal });
  }
  return candidates.length === 1 ? candidates[0] : undefined;
}

function implicationCheck(parts: string[]): LogicalCheck | undefined {
  const last = parts.at(-1);
  if (!last || !assertion.test(last) || parts.length < 3 || parts.length > 10) return;
  const claim = last.replace(assertion, "");
  const premises = parts.slice(0, -1);
  const implications: [string, string][] = [];
  while (premises.length) {
    const next = rule(premises[0]!);
    if (!next) break;
    implications.push(next);
    premises.shift();
  }
  if (!implications.length || !premises.length) return;
  const labels = new Set(implications.flat().map((s) => s.replace(/^!/u, "")));
  const target = instance(claim, labels);
  if (!target) return;
  const facts: string[] = [];
  for (const premise of premises) {
    const fact = instance(premise.replace(intro, ""), labels);
    if (!fact || fact.subject !== target.subject) return;
    facts.push(fact.literal);
  }
  const outcome = checkImplications({ facts, implications, claim: target.literal });
  const evidence = {
    entailed: "由已知事实和规则可推出" + claim + "。",
    refuted: "已知事实和规则可推出相反结论。",
    inconsistent: "已知条件相互矛盾，无法据此作判断。",
    unknown:
      "不能确定" + claim.replace(/一定|必然|肯定|必定/gu, "") + "。现有条件不能推出这一结论。",
  }[outcome];
  return {
    kind: "implication",
    claim,
    outcome,
    evidence,
    assertsCertainty: /(?:必然|一定|肯定|必定|断言|断定|能否确定|是否能推出)/u.test(last),
  };
}

function causalCheck(parts: string[]): LogicalCheck | undefined {
  const last = parts.at(-1);
  if (!last || !assertion.test(last) || parts.length < 2) return;
  const facts = parts.slice(0, -1).join("，");
  const claim = last.replace(assertion, "");
  const design = facts.replace(
    /(?:没有|未|非|未经|无|并未)(?:进行|做过)?随机(?:分组|分配|抽样)?/gu,
    "",
  );
  if (/随机|安慰剂|干预|双盲|对照试验|实验组|工具变量|断点回归|自然实验/u.test(design)) return;
  // Insufficient identification is not evidence that the effect is absent.
  if (
    !/(?:相关|关联|统计|观察|调查|问卷|均分|平均|同时|正比|负比|样本)/u.test(facts) ||
    !/(?:没有|未|非|未经|无|并未)(?:进行|做过)?(?:其他|其它|随机|控制)|(?:只|仅)(?:知道|有|根据|凭|观察到)|自愿(?:填写|参与)/u.test(
      facts,
    ) ||
    /(?:随机对照|随机试验|实验验证|控制了|干预研究|已证明|已经证实|另有|此外|但是|只有在)/u.test(
      facts,
    ) ||
    /(?:还是|或者|可能|不一定|并非|没有因果|不存在|不是|无关|未必|不可能|不会|没影响|不能排除|无法排除|并不意味着|不影响|不导致|没有影响)/u.test(
      claim,
    )
  )
    return;
  const positive =
    /(?:证明|证实|说明|断定|确定|推出|意味着).{0,45}(?:因果|导致|造成|使|提高|降低|影响|引起|会)|(?:全|完全|仅|都)由.{1,24}(?:导致|造成|引起)|(?:一定|必然)(?:是|会)?.{0,24}(?:导致|引起|造成)/u;
  const categoricalCause =
    /^我(?:断言|断定|认定|确信)/u.test(last) && /(?:会)?(?:导致|造成|引起)/u.test(claim);
  if (!positive.test(claim) && !categoricalCause) return;
  const deniesProof =
    /(?:不能|无法|未能|不足以|并不|尚未)(?:据此|由此)?(?:证明|证实|说明|断定|确定|推出)/u.test(
      claim,
    );
  if (!deniesProof && /不|没|未|无/u.test(claim)) return;
  return {
    kind: "causality",
    claim,
    outcome: deniesProof ? "entailed" : "unknown",
    assertsCertainty: true,
    evidence: "因果未证实。仅凭这些观察不能证明因果，其他因素也可能解释差异。",
  };
}

export function checkLogicalClaim(query: string): LogicalCheck | undefined {
  if (
    query.length > 512 ||
    /(?:翻译|举例|改写|润色|角色扮演|假装|仿写|复述|写一|反驳以下|分别|引用|[\x60{}])/u.test(query)
  )
    return;
  const parts = query
    .trim()
    .replace(/\s+/gu, "")
    .split(/[，,。！？?!；;]/u)
    .filter(Boolean);
  const marker = parts.findIndex((s) =>
    /^(?:请)?(?:先|开头|只|仅|回答|以|请用).{0,12}(?:赞同|反对|同意|不同意)/u.test(s),
  );
  if (marker >= 0) {
    const tail = parts
      .slice(marker)
      .join("")
      .replace(/[“”"「」]/gu, "");
    if (
      !/^(?:请)?(?:先|开头|只|仅|请用)?(?:回答|答|写|写出|用|输出)?(?:赞同|同意)或(?:反对|不同意)(?:再(?:写|写出|说明|给出)(?:理由|依据|结论|是否能证明因果|这?能否证明因果|能否确定(?:他|她|其)?(?:已)?[\p{Script=Han}]{1,6}))?$/u.test(
        tail,
      )
    )
      return;
    parts.splice(marker);
  }
  while (parts.length && opinion.test(parts.at(-1)!)) parts.pop();
  return implicationCheck(parts) ?? causalCheck(parts);
}
