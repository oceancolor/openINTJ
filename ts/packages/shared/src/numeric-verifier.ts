/** Exact arithmetic for short, explicit decimal expressions. No execution of model text. */
interface Fraction {
  n: bigint;
  d: bigint;
}

const MAX_EXPRESSION = 256;
const MAX_LITERAL_DIGITS = 48;
const MAX_DEPTH = 16;
const MAX_ANSWER = 4096;

// Restrict normalization to mathematical glyphs. NFKC would also turn 2² into 22.
const normalize = (text: string) =>
  text
    .replace(/[０-９＋－＊／（）．＜＞＝！]/gu, (c) =>
      String.fromCharCode(c.charCodeAt(0) - 0xfee0),
    )
    .replace(/−/gu, "-")
    .replace(/×/gu, "*")
    .replace(/÷/gu, "/")
    .replace(/≤/gu, "<=")
    .replace(/≥/gu, ">=")
    .replace(/≠/gu, "!=");

// Positive denominators let comparisons use cross multiplication without rounding.
function combine(a: Fraction, op: string, b: Fraction): Fraction | undefined {
  if (op === "/") {
    if (b.n === 0n) return undefined;
    return b.n < 0n ? { n: -a.n * b.d, d: -a.d * b.n } : { n: a.n * b.d, d: a.d * b.n };
  }
  const d = a.d * b.d;
  if (op === "*") return { n: a.n * b.n, d };
  return { n: a.n * b.d + (op === "+" ? b.n : -b.n) * a.d, d };
}

function parse(text: string): Fraction | undefined {
  if (text.length > MAX_EXPRESSION) return undefined;
  // Keep every non-space token, including invalid characters. Never parse a valid prefix.
  const tokens = normalize(text).match(/\d+(?:\.\d+)?|\.\d+|\S/gu) ?? [];
  let index = 0;
  const expression = (minPrecedence: number, depth: number): Fraction | undefined => {
    if (depth > MAX_DEPTH) return undefined;
    const negative = tokens[index] === "-";
    if (negative || tokens[index] === "+") index++;
    const token = tokens[index++];
    if (!token) return undefined;
    let value: Fraction | undefined;
    if (token === "(") {
      value = expression(0, depth + 1);
      if (!value || tokens[index++] !== ")") return undefined;
    } else {
      if (!/^(?:\d+(?:\.\d+)?|\.\d+)$/u.test(token)) return undefined;
      const [whole, tail = ""] = token.split(".");
      const digits = whole + tail;
      if (digits.length > MAX_LITERAL_DIGITS) return undefined;
      value = { n: BigInt(digits), d: 10n ** BigInt(tail.length) };
    }
    if (negative) value.n = -value.n;
    while (index < tokens.length) {
      const op = tokens[index]!;
      const precedence = op === "*" || op === "/" ? 2 : op === "+" || op === "-" ? 1 : 0;
      if (precedence <= minPrecedence) break;
      index++;
      const right = expression(precedence, depth);
      if (!right) return undefined;
      value = combine(value, op, right);
      if (!value) return undefined;
    }
    return value;
  };
  const value = expression(0, 0);
  return index === tokens.length ? value : undefined;
}

function decimal({ n, d }: Fraction): string | undefined {
  const magnitude = n < 0n ? -n : n;
  let remainder = magnitude % d;
  let result = (n < 0n ? "-" : "") + (magnitude / d).toString();
  if (remainder !== 0n) result += ".";
  while (remainder !== 0n && result.length < MAX_EXPRESSION) {
    remainder *= 10n;
    result += (remainder / d).toString();
    remainder %= d;
  }
  return remainder === 0n && result.length <= MAX_EXPRESSION ? result : undefined;
}

/** Returns a canonical decimal, or undefined for unsupported, non-terminating or oversized results. */
export const evaluateNumericExpression = (text: string): string | undefined => {
  const value = parse(text);
  return value && decimal(value);
};

function compare(a: Fraction, op: string, b: Fraction): boolean | undefined {
  const diff = a.n * b.d - b.n * a.d;
  switch (op) {
    case "=":
    case "==":
      return diff === 0n;
    case "!=":
      return diff !== 0n;
    case ">":
      return diff > 0n;
    case "<":
      return diff < 0n;
    case ">=":
      return diff >= 0n;
    case "<=":
      return diff <= 0n;
    default:
      return undefined;
  }
}

/** Exact even when an intermediate value has no finite decimal representation. */
export const compareNumericExpressions = (
  left: string,
  operator: string,
  right: string,
): boolean | undefined => {
  if (operator.length > 8) return undefined;
  const a = parse(left);
  const b = parse(right);
  return a && b ? compare(a, normalize(operator).trim(), b) : undefined;
};

export interface ArithmeticClaimCheck {
  status: "verified" | "contradicted" | "unverified";
  checked: number;
  reason?: string;
}

// Accept whole quantitative clauses, not subexpressions extracted from identifiers,
// code, unit conversions, dates or hypothetical statements.
const label =
  /^(?:合计|总计|总价|金额|总金额|总费用|费用|成本|单价|余额|剩余|共计|计算结果|计算|核算|验算|结果|答案|结论|所以|因此|可得|(?:total|result|answer|sum)\b)(?:是|为|等于)?\s*[:：=]?\s*/iu;
const date = /\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})\b/u;

/** Only the explicit arithmetic relations are checked. This never certifies a whole deliverable. */
export const verifyArithmeticClaims = (text: string): ArithmeticClaimCheck => {
  if (text.length > MAX_ANSWER || /(?:\x60|~~~|<code\b)/iu.test(text))
    return { status: "unverified", checked: 0 };
  let checked = 0;
  // Do not split thousands groups. A fragment such as "000+1=..." is not a claim.
  for (const raw of normalize(text).split(/[，。；;\n]|,(?!\d{3}\b)|\.(?=\s|$)/u)) {
    let clause = raw.trim().replace(label, "");
    if (!/[=<>]/u.test(clause) || date.test(clause)) continue;
    if (clause.endsWith("元")) {
      clause = clause.replace(/(?<=\d)\s*元(?=\s*(?:[-+*/!<>=)]|$))/gu, "");
    } else {
      clause = clause.replace(/(?<=\d)\s*(?:个|件|人|次|份|张|盒|包|本)$/u, "");
    }
    const parts = clause.split(/(==|!=|<=|>=|[=<>])/u).map((s) => s.trim());
    const values = parts.filter((_, i) => i % 2 === 0).map(parse);
    if (values.some((v) => !v)) continue;
    for (let i = 1; i < values.length; i++) {
      const a = values[i - 1]!;
      const b = values[i]!;
      const op = parts[2 * i - 1]!;
      checked++;
      if (compare(a, op, b)) continue;
      const statement = parts.slice(2 * i - 2, 2 * i + 1).join("");
      const left = decimal(a);
      const right = decimal(b);
      const evidence = left && right ? "左侧为" + left + "，右侧为" + right + "。" : "";
      return {
        status: "contradicted",
        checked,
        reason: "算式 " + statement + " 不成立。" + evidence,
      };
    }
  }
  return { status: checked > 0 ? "verified" : "unverified", checked };
};
