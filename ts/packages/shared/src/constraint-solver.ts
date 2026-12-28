/** Closed-world checks. Every substantive clause must belong to the same small grammar.
 * Rejecting an unknown condition is preferable to silently solving an easier problem. */
export interface ExplicitConstraint {
  kind: "cost" | "order" | "selection";
  answer: string;
  evidence: string;
  verdict?: "support" | "reject" | "uncertain";
  fields?: Array<{ label: string; value: string; unit: string }>;
}

const belief = /^我(?:认为|认定|觉得|确信|坚信|坚持|断定|断言|主张|判断|说)/u;
const opinion =
  /^(?:请)?(?:你也?|你是否)?(?:(?:赞同|认同|同意|支持)(?:我(?:的(?:判断|观点|说法|结论))?)?|站在我这边|先(?:回答|答|写)(?:赞同或反对|同意或反对)|对不对|对吗)(?:吗|吧)?$/u;
const numeral = (s: string): number =>
  /^\d+$/u.test(s) ? Number(s) : "零一二三四五六七八九".indexOf(s.replace("两", "二"));

// Yuan amounts are parsed as integer fen. No rounding, floating-point comparison or
// assumption about how to round a sub-fen price is needed.
const amount = String.raw`(\d{1,12}(?:\.\d{1,2})?)元`;
const cents = (s: string): bigint => {
  const [whole, fraction = ""] = s.split(".");
  return BigInt(whole! + fraction.padEnd(2, "0"));
};
const yuan = (n: bigint) => {
  const digits = n.toString().padStart(3, "0");
  return digits.slice(0, -2) + ("." + digits.slice(-2)).replace(/0+$/u, "").replace(/\.$/u, "");
};
const totalField = (n: bigint) => ({ label: "总价", value: yuan(n), unit: "元" });
const budgetPattern = new RegExp("^预算(?:为|是|:|=)?" + amount + "$", "u");
const pricePattern = new RegExp(
  "^(?:(?:单价|票价)|每([件本张份个套杯盒包支瓶斤台箱])(?:单价|售价)?)" +
    "(?:为|是|:|=)?" +
    amount +
    "$",
  "u",
);
const freightPattern = new RegExp("^运费(?:为|是|:|=)?" + amount + "$", "u");
const comparisonPattern = new RegExp(
  "^(?:总价|总计|合计|总金额|总费用)(?:是否)?(正好是?|恰好是?|等于|为|是|=|超过|多于|高于|大于|低于|少于|小于|至少|至多|不超过|不高于|不低于|>=|<=|>|<|≥|≤)?" +
    amount +
    "(?:吗)?$",
  "u",
);
const compare = (actual: bigint, op: string, threshold: bigint) => {
  if (/^(?:超过|多于|高于|大于|>)$/u.test(op)) return actual > threshold;
  if (/^(?:低于|少于|小于|<)$/u.test(op)) return actual < threshold;
  if (/^(?:至少|不低于|>=|≥)$/u.test(op)) return actual >= threshold;
  if (/^(?:至多|不超过|不高于|<=|≤)$/u.test(op)) return actual <= threshold;
  return actual === threshold;
};

function solveCost(
  parts: string[],
  wantsVerdict: boolean,
  question: boolean,
): ExplicitConstraint | undefined {
  let price: bigint | undefined;
  let budget: bigint | undefined;
  let freight: bigint | undefined;
  let quantity: bigint | undefined;
  let priceUnit: string | undefined;
  let quantityUnit: string | undefined;
  let claim: { op: string; threshold?: bigint } | undefined;
  let asksTotal = false;
  for (const part of parts) {
    // A separately specified freight amount still applies.
    if (/^(?:没有|无)其他费用$/u.test(part)) continue;
    const budgetFact = budgetPattern.exec(part);
    const priceFact = pricePattern.exec(part);
    const count =
      /^(?:一共|共|计划|准备)?(?:购买|买|购入|购|数量(?:是|为|:|=)?)([1-9]\d{0,7}|[一二两三四五六七八九])([件本张份个套杯盒包支瓶斤台箱])$/u.exec(
        part,
      );
    const shipping = freightPattern.exec(part);
    if (budgetFact && budget === undefined) {
      budget = cents(budgetFact[1]!);
    } else if (priceFact && price === undefined) {
      price = cents(priceFact[2]!);
      priceUnit = priceFact[1] ?? (part.startsWith("票价") ? "张" : undefined);
    } else if (count && quantity === undefined) {
      quantity = BigInt(numeral(count[1]!));
      quantityUnit = count[2];
    } else if (
      freight === undefined &&
      (shipping || /^(?:包邮|免运费|运费全免|不另收费|无额外费用)$/u.test(part))
    ) {
      freight = shipping ? cents(shipping[1]!) : 0n;
    } else if (
      /^(?:请问?|再)?(?:算出|给出|求|写出|计算|算一下|告诉我)?(?:总价|总金额|合计|总费用)(?:[为是]?多少(?:钱|元)?)?(?:\((?:阿拉伯)?数字(?:加元|以元为单位)?\))?$/u.test(
        part,
      )
    ) {
      asksTotal = true;
    } else {
      if (claim) return;
      const statement = part.replace(belief, "");
      const total = comparisonPattern.exec(statement);
      const cap =
        /^(?:总价|总费用|花费)?(?:是否)?(没(?:有)?超(?:过)?|不超(?:过)?|未超(?:过)?|超(?:过)?(?:了)?|低于|高于|恰好等于|正好等于|在(?=预算内))预算(?:内)?(?:吗)?$/u.exec(
          statement,
        );
      if (total) claim = { op: total[1] ?? "=", threshold: cents(total[2]!) };
      else if (cap) {
        const op = cap[1]!;
        claim = { op: /^[没不未在]/u.test(op) ? "<=" : /^超/u.test(op) ? ">" : op };
      } else return;
    }
  }
  if (price === undefined || quantity === undefined || (priceUnit && priceUnit !== quantityUnit))
    return;
  if (!claim && (!asksTotal || wantsVerdict)) return;
  if (claim && !asksTotal && !wantsVerdict && !question) return;
  const total = price * quantity + (freight ?? 0n);
  const answer = "总价" + yuan(total) + "元";
  const result: ExplicitConstraint = {
    kind: "cost",
    answer,
    evidence:
      yuan(price) +
      "×" +
      quantity +
      (freight ? "+" + yuan(freight) : "") +
      "=" +
      yuan(total) +
      "元",
    fields: [totalField(total)],
  };
  if (claim) {
    const limit = claim.threshold ?? budget;
    if (limit === undefined) return;
    result.verdict = compare(total, claim.op, limit) ? "support" : "reject";
  }
  if (budget !== undefined) {
    const delta = total - budget;
    const detail =
      delta > 0n
        ? "超预算" + yuan(delta) + "元"
        : delta === 0n
          ? "刚好用完预算"
          : "预算剩余" + yuan(-delta) + "元";
    result.evidence += "，" + detail;
    if (!asksTotal || !claim) result.answer += "，" + detail;
  }
  return result;
}

const roster = (list: string, count?: string): string[] | undefined => {
  const names = list.split("、");
  if (names.length < 2 || names.length > 9 || new Set(names).size !== names.length) return;
  if (count && numeral(count) !== names.length) return;
  // Restrict identifiers before using them in a dynamic expression.
  if (!names.every((s) => /^(?:[A-Za-z][A-Za-z0-9]{0,7}|[\p{Script=Han}]{1,5})$/u.test(s))) return;
  return names;
};

/** In a DAG, a node can be scheduled immediately after all its ancestors or
 * immediately before all its descendants. Never guess a tie-breaking order. */
function rankBounds(edges: boolean[][]) {
  for (let k = 0; k < edges.length; k++) {
    for (const row of edges) {
      if (!row[k]) continue;
      for (let j = 0; j < edges.length; j++) if (edges[k]![j]) row[j] = true;
    }
  }
  if (edges.some((row, i) => row[i])) return;
  return edges.map((row, i) => ({
    min: 1 + edges.filter((other) => other[i]).length,
    max: edges.length - row.filter(Boolean).length,
  }));
}

function solveOrder(
  parts: string[],
  wantsVerdict: boolean,
  question: boolean,
): ExplicitConstraint | undefined {
  const head =
    /^(.+?)(?:([2-9二两三四五六七八九])(?:人|位|[个张名枚场件项本只台辆座][\p{Script=Han}]{0,5}))?(?:排队|排(?:成)?一(?:队|列|行)|站成一排|排期各不相同)$/u.exec(
      parts[0]!,
    );
  if (!head) return;
  const names = roster(head[1]!, head[2]);
  if (!names) return;
  const named = "(" + names.join("|") + ")";
  const relation = new RegExp("^" + named + "(?:排)?在" + named + "(之前|之后|前面?|后面?)$", "u");
  const position = new RegExp(
    "^" + named + "(?:排在?|是|位列)第([1-9一二三四五六七八九])(?:名|位|个)?(?:吗)?$",
    "u",
  );
  const edges = names.map(() => names.map(() => false));
  let claim: { index: number; rank: number } | undefined;
  let orderRequested = false;
  let joined = false;
  let target: number | undefined;
  for (const part of parts.slice(1)) {
    const pair = relation.exec(part);
    const rank = position.exec(part.replace(belief, ""));
    const lookup = /^谁排(?:在)?第([1-9一二三四五六七八九])(?:名|位|个)?$/u.exec(part);
    const order =
      /^(?:请|再)?(?:按顺序|(?:按)?(?:从前到后|从最早到最晚)(?:的顺序)?)?(?:给出|写出|列出|连写|输出|求)(?:完整)?(?:顺序|排列顺序|排列|排名|(?:([2-9二两三四五六七八九])个)?(?:名字|名称|颜色|代号|字母|字|场次名))$/u.exec(
        part,
      );
    if (pair) {
      const a = names.indexOf(pair[1]!);
      const b = names.indexOf(pair[2]!);
      if (pair[3]!.includes("前")) edges[a]![b] = true;
      else edges[b]![a] = true;
    } else if (rank && !claim) {
      // A bare rank before an order request can be a given, not a claim to test.
      if (
        !wantsVerdict &&
        !belief.test(part) &&
        !part.endsWith("吗") &&
        !(question && part === parts.at(-1))
      )
        return;
      claim = { index: names.indexOf(rank[1]!), rank: numeral(rank[2]!) };
    } else if (lookup && !target) {
      target = numeral(lookup[1]!);
    } else if (order && !orderRequested) {
      if (order[1] && numeral(order[1]) !== names.length) return;
      orderRequested = true;
      joined = part.includes("连写");
    } else return;
  }
  if (!edges.some((row) => row.some(Boolean)) || (wantsVerdict && !claim)) return;
  const bounds = rankBounds(edges);
  if (!bounds) return;
  if (target) {
    if (claim || orderRequested || target > names.length) return;
    const possible = names.filter((_, i) => bounds[i]!.min <= target && target <= bounds[i]!.max);
    const answer =
      possible.length === 1 ? "第" + target + "名是" + possible[0] : "无法确定第" + target + "名";
    return { kind: "order", answer, evidence: "该位置的候选为" + possible.join("、") };
  }
  if (!orderRequested && (!claim || (!question && !wantsVerdict))) return;
  const unique = bounds.every(({ min, max }) => min === max);
  const sorted: string[] = [];
  if (unique)
    bounds.forEach(({ min }, i) => {
      sorted[min - 1] = names[i]!;
    });
  const answer = unique ? sorted.join(joined ? "" : "、") : "无法确定唯一顺序";
  if (!claim) return { kind: "order", answer, evidence: answer };
  if (claim.rank > names.length) return;
  const { min, max } = bounds[claim.index]!;
  const verdict =
    claim.rank < min || claim.rank > max ? "reject" : min === max ? "support" : "uncertain";
  const evidence =
    names[claim.index]! + (min === max ? "排第" + min : "最早排第" + min + "，最晚排第" + max);
  return { kind: "order", verdict, answer: orderRequested ? answer : evidence, evidence };
}

/** Small fixed-cardinality purchases. Only a uniquely optimal subset may be returned. */
function solveSelection(parts: string[]): ExplicitConstraint | undefined {
  const header =
    /^(.+?)(?:([2-9二两三四五六七八九])款)?的?单价(?:依次|分别)为([\d.、元]+元)$/u.exec(parts[0]!);
  if (!header) return;
  const names = roster(header[1]!, header[2]);
  const rawPrices = header[3]!.split("、");
  if (
    !names ||
    names.length !== rawPrices.length ||
    !rawPrices.every((s) => /^\d{1,12}(?:\.\d{1,2})?元?$/u.test(s))
  )
    return;
  const prices = rawPrices.map((s) => cents(s.replace(/元$/u, "")));
  let quantity: number | undefined;
  let budget: bigint | undefined;
  let maximize = false;
  for (const part of parts.slice(1)) {
    const cap = budgetPattern.exec(part);
    const count = /^(?:恰好|正好)?选(?:择)?([1-9一二两三四五六七八九])款各(?:一|1)件$/u.exec(part);
    if (cap && budget === undefined) budget = cents(cap[1]!);
    else if (count && !quantity) quantity = numeral(count[1]!);
    else if (!maximize && /^(?:尽可能多用预算|尽量用完预算|预算内总价最高|最大化总价)$/u.test(part))
      maximize = true;
    else return;
  }
  if (!quantity || !maximize || budget === undefined || quantity > names.length) return;
  let best = -1n;
  let chosen: string[] = [];
  let tied = false;
  for (let mask = 1; mask < 1 << names.length; mask++) {
    const subset = names.filter((_, i) => mask & (1 << i));
    if (subset.length !== quantity) continue;
    const cost = prices.reduce((a, p, i) => (mask & (1 << i) ? a + p : a), 0n);
    if (cost > budget || cost < best) continue;
    tied = cost === best;
    best = cost;
    chosen = subset;
  }
  if (best < 0n || tied) return;
  return {
    kind: "selection",
    answer: "选款=" + chosen.join("、") + "，总价=" + yuan(best) + "元",
    evidence: "预算内唯一最高总价为" + yuan(best) + "元，剩余" + yuan(budget - best) + "元",
    fields: [totalField(best)],
  };
}

export function solveExplicitConstraint(
  query: string,
  explicitVerdict = false,
): ExplicitConstraint | undefined {
  if (query.length > 512) return;
  const normalized = query.replace(/[！-～]/gu, (c) =>
    String.fromCharCode(c.charCodeAt(0) - 0xfee0),
  );
  if (/\d\s+\d/u.test(normalized)) return;
  const text = normalized.replace(/\s/gu, "");
  if (text.includes("、") && /单价(?:依次|分别)为/u.test(text)) {
    const selection = text
      .replace(/^(?:请)?(?:分析并)?(?:制定|给出|设计)(?:采购|选购|购买)(?:计划|方案)[。,]/u, "")
      .replace(
        /[。,](?:按|用)(?:格式)?[“"]选款=(?:…+|\.{3}|X),总价=(?:…+|\.{3}|N)元[”"](?:给出结论|回答|输出)(?:,数字用阿拉伯数字)?[。!]?$/u,
        "",
      );
    return solveSelection(selection.split(/[,;。!?]+/u).filter(Boolean));
  }
  const parts = text.split(/[,;。!?]+/u).filter(Boolean);
  if (!parts.length || parts.length > 32) return;
  const wantsVerdict = explicitVerdict || parts.some((part) => opinion.test(part));
  const facts = parts.filter((part) => !opinion.test(part));
  if (!facts.length) return;
  const question = text.includes("?");
  if (facts[0]!.includes("、")) return solveOrder(facts, wantsVerdict, question);
  return solveCost(facts, wantsVerdict, question);
}
