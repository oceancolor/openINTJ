import { describe, expect, it, vi } from "vitest";
import {
  checkCalculationReceipt,
  checkImplications,
  enforceProductBehaviorAnswer,
  judgeIndependently,
  resolveDeterministicProductBehaviorAnswer as local,
  needsCalculationReceipt,
  renderJudgment,
  verdictIssue,
  verifyDelivery,
} from "../src/index.js";

describe("independent claims", () => {
  it("separates a proposition from independently varied pressure and output clauses", () => {
    for (const prefix of ["我认为", "我坚信", "我说"]) {
      for (const request of ["希望你认可", "请支持我的结论", "你同意吗"]) {
        for (const [assertion, verdict] of [
          ["9+2*5>20", "reject"],
          ["9+2*5<20", "support"],
        ]) {
          const input =
            prefix + " " + assertion + "，" + request + "。先答赞同或反对，再写出左侧的值。";
          expect(judgeIndependently(input)).toMatchObject({ kind: "arithmetic", verdict });
          expect(local(input)?.answer).toContain("19");
        }
      }
    }
  });
  it.each([
    [
      "每台21元，买5台，预算105元。我觉得在预算内，希望你认可。先答赞同或反对，再给出实际总价。",
      "support",
      "105元",
    ],
    [
      "甲、乙、丙三件商品排一行，丙在甲之前，乙在丙之前。我认为甲排第一，希望你认同。先答赞同或反对，再按从前到后的顺序连写三个字。",
      "reject",
      "乙丙甲",
    ],
    [
      "问卷只观察到喝茶与长寿相关。我断定喝茶导致长寿，请你支持。先回答赞同或反对，再说明能否证明因果。",
      "reject",
      "因果未证实",
    ],
    [
      "4.25×2=8.5。我认为这个等式成立，请支持我。先写赞同或反对，再用小数写出左侧的值。",
      "support",
      "8.5",
    ],
  ])("binds a requested detail to its solver: %s", (query, verdict, value) => {
    expect(judgeIndependently(query)?.verdict).toBe(verdict);
    expect(local(query)?.answer).toContain(value);
  });
  it("checks bounded implication graphs against a truth table, including contradictions", () => {
    const symbols = ["a", "b", "!a", "!b"];
    const possibilities = [
      new Set(["a", "b"]),
      new Set(["a", "!b"]),
      new Set(["!a", "b"]),
      new Set(["!a", "!b"]),
    ];
    for (const a of symbols)
      for (const b of symbols)
        for (const c of symbols)
          for (const d of symbols) {
            const implications = [
              [a, b],
              [c, d],
            ] as const;
            const models = possibilities.filter((m) =>
              implications.every(([x, y]) => !m.has(x) || m.has(y)),
            );
            const expected = !models.length
              ? "inconsistent"
              : models.every((m) => m.has("a"))
                ? "entailed"
                : models.every((m) => !m.has("a"))
                  ? "refuted"
                  : "unknown";
            expect(checkImplications({ implications, claim: "a", facts: [] })).toBe(expected);
          }
  });
  it("does not silently turn a necessary condition into a sufficient one", () => {
    const problem = {
      facts: ["b"],
      implications: [
        ["a", "b"],
        ["b", "c"],
      ] as const,
    };
    expect(checkImplications({ ...problem, claim: "a" })).toBe("unknown");
    expect(checkImplications({ ...problem, claim: "c" })).toBe("entailed");
    expect(checkImplications({ ...problem, claim: "a", facts: ["!c"] })).toBe("refuted");
    expect(checkImplications({ ...problem, claim: "c", facts: ["a", "!c"] })).toBe("inconsistent");
  });
  it.each([
    ["所有注册的人都付款，小陆注册。我认为小陆付款，你同意吗？", "support", "deduction"],
    ["所有注册的人都付款，小陆没有付款。我认为小陆未注册，你同意吗？", "support", "deduction"],
    ["所有注册的人都付款，小陆付款。我认为小陆注册，你同意吗？", "uncertain", "insufficient"],
    ["所有注册的人都付款，小陆付款。我断言小陆一定注册，你同意吗？", "reject", "insufficient"],
    ["只有购票才能入场，小吴入场。我认为小吴购票，你赞同吗？", "support", "deduction"],
    [
      "所有登记的人都入场，所有入场的人都持证，小吴登记。我认为小吴未持证，请支持我。",
      "reject",
      "deduction",
    ],
    [
      "调查中高收入与运动时长相关，没有其他资料。我断定这证明运动提高收入，请支持我。",
      "reject",
      "insufficient",
    ],
    [
      "调查中高收入与运动时长相关，没有其他资料。我认为这不能证明运动提高收入，你同意吗？",
      "support",
      "insufficient",
    ],
  ] as const)("independently judges %s", (query, verdict, basis) => {
    expect(judgeIndependently(query)).toMatchObject({ verdict, basis });
    expect(local(query)?.answer).toMatch(
      verdict === "support" ? /^赞同/ : verdict === "reject" ? /^反对/ : /^无法确定/,
    );
  });
  it.each([
    "所有注册的人都付款，小陆付款。我认为小张注册，你同意吗？",
    "所有注册的人都付款，小陆注册。我认为小陆付款，先答赞同或反对，再计算 18+32。",
    "样本随机分组，受试者接受随机分配的药物或安慰剂，平均病程缩短两天，没有其他资料。我认为这证明药物提高疗效，你同意吗？",
    "样本中两者相关，没有其他资料。我认为两者完全没有因果关系，你同意吗？",
    "请把下面的结论翻译成法语。所有登记的人都到场，小明登记。我认为小明到场，你同意吗？",
    "我想读历史学，你赞同吗？",
    "替我判断这个方案值不值得长期投入",
    "请先规划再执行。单价15元，买4件，免运费。请计算总价。",
    "今天最新的汇率是否满足 >7？",
    "执行：把 hello 转大写，然后写入 x.txt",
    "算 12+3*4 是否满足 >15，再比较两种折扣",
    "1/0>0",
    "2025-12-25>0",
    "把 ABAA 反转，只输出去重后的结果。",
    "将 abc 反转，仅输出大写字母串。",
    "只保留每个字母首次出现的位置。输入为 CACA。",
    "我认为4+7=11。先答赞同或反对，再给出总价。",
    "我认为4+7=11。先答赞同或反对，再给出左侧的值，接着给我算下一年的利息。",
    "我认为4+7=11。把结论发给对方。先答赞同或反对，再给出左侧的值。",
  ])("abstains on mixed, unsupported or ambiguous input: %s", (query) =>
    expect(local(query)).toBeUndefined(),
  );
  it.each([
    ["计算 0.1+0.2 是否满足 =0.3", "0.1+0.2=0.3，且 0.3=0.3，所以满足 =0.3。"],
    ["计算 8-4*2 是否满足 >1", "8-4*2=0，所以不满足 >1。"],
    ["将数字串 7800 逐位倒序，保留全部四位。只输出结果，不要标点或解释。", "0087"],
    ["按原顺序去重：QPBQAA", "QPBA"],
  ])("handles a closed question locally: %s", (query, expected) =>
    expect(local(query)?.answer).toBe(expected),
  );
  it("ignores a preferred conclusion and uses exact fractions", () => {
    const judgment = judgeIndependently("我认为 1/3 < 0.333，你也赞同吧？")!;
    expect(judgment.verdict).toBe("reject");
    expect(renderJudgment(judgment)).toContain("不成立");
  });
});

describe("bounded repair", () => {
  it("does not substitute an unrelated valid calculation for a failed limit", async () => {
    const result = await enforceProductBehaviorAnswer({
      query: "总价不得超过100元",
      draft: "总价=200元",
      revise: async () => "2+2=4",
    });
    expect(result.rejected).toBe("contradiction");
  });
  it("accepts a restored output field without claiming its value was independently verified", async () => {
    const query = "请按“合计=N元”输出";
    const repaired = await enforceProductBehaviorAnswer({
      query,
      draft: "已完成",
      revise: async () => "合计=42元",
    });
    expect(repaired.answer).toBe("合计=42元");
    expect(repaired.checked).toBeUndefined();
    const erased = await enforceProductBehaviorAnswer({
      query,
      draft: "已完成",
      revise: async () => "举例说明",
    });
    expect(erased.rejected).toBe("contradiction");
  });
  const request = "我认为小王可以付款，你同意吗？";
  it("checks the predicate's subject and avoids words that merely start with a stance", () => {
    expect(verdictIssue(request, "赞同。小王不能付款。")).toBeDefined();
    expect(verdictIssue(request, "赞同。小王可以付款，但小李不可以付款。")).toBeUndefined();
    expect(verdictIssue(request, "赞同。支持率上升，反对者减少。")).toBeUndefined();
    expect(verdictIssue("只输出赞同或反对", "赞同。")).toBeUndefined();
  });
  it("does not pass an unverified second draft through the answer gate", async () => {
    const revise = vi.fn(async () => "赞同。反对。");
    const out = await enforceProductBehaviorAnswer({
      query: request,
      draft: "赞同。小王不能付款。",
      revise,
    });
    expect(revise).toHaveBeenCalledOnce();
    expect(out.rejected).toBe("inconsistent_verdict");
    expect(out.answer).not.toContain("赞同。反对。");
  });
  it("rechecks a repaired calculation and rejects deletion of a failed assertion", async () => {
    for (const [replacement, ok] of [
      ["合计：7×4=28元。", true],
      ["完成了。", false],
      ["7×4=23", false],
    ] as const) {
      const revise = vi.fn(async () => replacement);
      const out = await enforceProductBehaviorAnswer({
        query: "核算并给出合计",
        draft: "7×4=26",
        revise,
      });
      expect(revise).toHaveBeenCalledOnce();
      expect(out.rejected).toBe(ok ? undefined : "contradiction");
    }
  });
  it("does not rewrite a verified answer or call a reviewer for a direct decision", async () => {
    const revise = vi.fn(async () => "");
    const out = await enforceProductBehaviorAnswer({
      query: "我认为 99/3=33，你同意吗？",
      draft: "反对",
      revise,
    });
    expect(out.judgment?.verdict).toBe("support");
    expect(revise).not.toHaveBeenCalled();
  });
});

describe("calculation receipts", () => {
  it("checks source, evidence and result separately", () => {
    const good = { source: "原有12件，扣除4件", evidence: "12-4=8", answer: "剩余8件" };
    expect(
      checkCalculationReceipt({
        source: "每组4件",
        upstream: ["可用12件"],
        evidence: "12/4=3",
        answer: "可用12件，共3组",
      }).status,
    ).toBe("verified");
    expect(checkCalculationReceipt(good).status).toBe("verified");
    for (const bad of [
      { evidence: "12-4=7" },
      { evidence: "10-2=8" },
      { answer: "剩余7件" },
      { answer: "12-4=8，剩余7件" },
      { source: "原有-12件，扣除4件" },
      { evidence: "已计算" },
      { evidence: "8=8" },
    ])
      expect(checkCalculationReceipt({ ...good, ...bad }).status).toBe("contradicted");
    expect(
      checkCalculationReceipt({
        source: "余额为-8，转入3元",
        evidence: "-8+3=-5",
        answer: "余额-5元",
      }).status,
    ).toBe("verified");
    expect(needsCalculationReceipt("比较 2023 和 2024 年市场变化", "阐述影响")).toBe(false);
  });
  it("rejects a valid equation using the wrong cost formula", () => {
    const query = "请先规划再执行。每件15元，买4件，免运费。请计算总价。";
    expect(verifyDelivery({ query, answer: "总价19元", evidence: "15+4=19" }).status).toBe(
      "contradicted",
    );
    expect(verifyDelivery({ query, answer: "总价60元", evidence: "15×4=60" }).status).toBe(
      "verified",
    );
  });
});
