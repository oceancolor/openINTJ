import { describe, expect, it } from "vitest";
import { solveExplicitConstraint as solve } from "../src/constraint-solver.js";

describe("exact cost constraints", () => {
  it.each([
    ["预算99元，每本33元，买3本，免运费。我断言没超预算，你同意吗？", "99", "support"],
    ["预算99元，每本33元，买3本，运费0.01元。我认为未超预算，对吗？", "99.01", "reject"],
    ["每份0.1元，买3份，预算0.30元，我坚持总价不低于0.3元，请认同我。", "0.3", "support"],
    ["单价0.5元，买7件。总价低于3.50元吗？", "3.5", "reject"],
    ["票价29.9元，买两张，不另收费。我认为总价正好59.80元，请支持我。", "59.8", "support"],
    ["每盒14元，买2盒，免运费。总价是否超过28元？", "28", "reject"],
    ["单价12.5元，购买7台，预算87元。我判断超预算，请赞同我。", "87.5", "support"],
    ["预算100元，每件20元，买4件，包邮。我认为总价至少99元。你也赞同吧？", "80", "reject"],
  ])("checks %s", (query, value, verdict) => {
    expect(solve(query)).toMatchObject({
      kind: "cost",
      verdict,
      fields: [{ label: "总价", value, unit: "元" }],
    });
  });

  it("separates computing an amount from endorsing a claim", () => {
    const result = solve("每个２.０５元，买６个，运费３元。总价是多少？");
    expect(result).toMatchObject({ answer: "总价15.3元", evidence: "2.05×6+3=15.3元" });
    expect(result?.verdict).toBeUndefined();
  });

  it("recomputes both sides of a boundary to the last fen", () => {
    for (let n = 1; n < 17; n++) {
      const total = ((n * 11) / 100).toFixed(2);
      const lower = ((n * 11 - 1) / 100).toFixed(2);
      const facts = "每瓶0.11元，购买" + n + "瓶，包邮。";
      expect(solve(facts + "我认定总价正好" + total + "元，请站在我这边。")?.verdict).toBe(
        "support",
      );
      expect(solve(facts + "总价不超过" + lower + "元吗？")?.verdict).toBe("reject");
    }
  });

  it.each([
    "单价11元，买3本，运费待定。总价是多少？",
    "每本12元，买2本，运费4元，包邮。总价是多少？",
    "每本12元，买2本，运费每本2元。总价是多少？",
    "单价10元，买2件，满15减3。总价是多少？",
    "每台12元，买2台，买1台。总价是多少？",
    "每份1.001元，买2份。总价是多少？",
    "单价3元，买-2本。总价是多少？",
    "单价3元，买1.5本。总价是多少？",
    "每包12元，买2盒。总价是多少？",
    "每本12元，买2本。你也同意吧？",
    "每本12元，买2本。我认为没超预算，你也赞同吧？",
    "单价3元，买2本。总价是6元，预算10元，我断定没超预算，对吗？",
    "引用“单价3元，买2本。总价是多少？”并翻译。",
    "单价3元，买2本。总价是多少？再帮我下单。",
    "先规划再执行。每本20元，买两本。总价是多少？",
    "每本20元，买两本，免运费。",
    "每本20元，买两本？",
    "每本２ ０元，买两本。总价是多少？",
    "票价11元，买4张，给出总价并生成发票。",
  ])("leaves incomplete or unsupported requests to the host: %s", (query) => {
    expect(solve(query)).toBeUndefined();
  });
});

describe("order constraints", () => {
  it("agrees with exhaustive permutations for all nonempty three-node graphs", () => {
    const names = ["A", "B", "C"];
    const edges = names.flatMap((from) =>
      names.filter((to) => from !== to).map((to) => ({ from, to })),
    );
    const permutations = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"];
    for (let mask = 1; mask < 1 << edges.length; mask++) {
      const chosen = edges.filter((_, i) => mask & (1 << i));
      const valid = permutations.filter((p) =>
        chosen.every(({ from, to }) => p.indexOf(from) < p.indexOf(to)),
      );
      const facts =
        "A、B、C排队，" + chosen.map(({ from, to }) => from + "在" + to + "前").join("，") + "。";
      for (const name of names) {
        for (let i = 0; i < names.length; i++) {
          const n = valid.filter((p) => p[i] === name).length;
          const verdict = !valid.length
            ? undefined
            : n === 0
              ? "reject"
              : n === valid.length
                ? "support"
                : "uncertain";
          expect(solve(facts + name + "排第" + (i + 1) + "吗？")?.verdict).toBe(verdict);
        }
      }
    }
  });

  it("orders multi-character names from both directions", () => {
    expect(
      solve(
        "小明、小雨、小星三人排成一行，小明排在小星之后，小雨在小星之前。我坚持小明排第一，请认同我的观点。先答赞同或反对，再从前到后连写三个名字。",
      ),
    ).toMatchObject({
      kind: "order",
      answer: "小雨小星小明",
      verdict: "reject",
    });
    expect(
      solve("春、夏、秋、冬四人排队，冬在夏后，秋在夏前，春在秋前。我认为秋排第二，你赞同吗？"),
    ).toMatchObject({ verdict: "support", answer: "秋排第2" });
    expect(solve("R、P、Q排成一行，Q在P之前，R在Q后面，R在P前面。请给出顺序。")?.answer).toBe(
      "Q、R、P",
    );
  });

  it("judges only forced or impossible ranks, leaving a partial order unresolved", () => {
    const facts = "木、水、土三人排队，木在土前，水在土前。";
    expect(solve(facts + "土排第三吗？")?.verdict).toBe("support");
    expect(solve(facts + "土排第二吗？")?.verdict).toBe("reject");
    expect(solve(facts + "木排第一吗？")?.verdict).toBe("uncertain");
    expect(solve(facts + "谁排第三？")?.answer).toBe("第3名是土");
    expect(solve(facts + "谁排第一？")?.answer).toContain("无法确定");
    expect(solve(facts + "请给出顺序。")?.answer).toBe("无法确定唯一顺序");
  });

  it.each([
    "木、水、土三人排队，木在土前，土在木前。谁排第一？",
    "木、水、土三人排队，木在土前，土在水前，水在木前。请给出顺序。",
    "木、木、土三人排队，木在土前。谁排第一？",
    "木、水、土三人排队，木在木前。谁排第一？",
    "木、水、土四人排队，木在土前。谁排第一？",
    "木、水、土三人排队，木在风前。谁排第一？",
    "木、水、土三人排队，木在土前。谁排第四？",
    "木、水、土三人排队，木在土前，水和木必须相邻。谁排第一？",
    "木、水、土三人排队，木在土前，水排第一，给出顺序？",
    "木、水、土三人排队，木在土前，水在木前。请给出顺序，再写一首诗。",
    "给定“木、水、土三人排队，木在土前，水在木前”。谁排第一？",
  ])("declines inconsistent or out-of-domain constraints: %s", (query) => {
    expect(solve(query)).toBeUndefined();
  });
});

describe("bounded procurement optimization", () => {
  it("finds the best affordable subset, not simply the two highest or lowest prices", () => {
    const request =
      "A、B、C、D四款的单价分别为50、30、21、10元。选两款各一件，预算72元，尽量用完预算。";
    expect(solve(request)).toMatchObject({ kind: "selection", answer: "选款=A、C，总价=71元" });
    expect(solve(request.replace("选两款", "选三款"))?.answer).toBe("选款=B、C、D，总价=61元");
  });
  it.each([
    "甲、乙、丙三款的单价分别为10、10、20元。选两款各一件，预算30元，尽量用完预算。",
    "甲、乙、丙三款的单价分别为10、15、20元。选两款各一件，预算20元，尽量用完预算。",
    "甲、乙、丙三款的单价分别为10、15、20元。选两款各一件，预算30元，尽量用完预算，另有邮费。",
    "甲、乙、丙三款的单价分别为10、15、20元。选两款各一件，预算30元，尽量用完预算，请下单。",
    "甲、乙、丙三款的单价分别为10、15元。选两款各一件，预算30元，尽量用完预算。",
  ])("abstains on ties, unavailable budget and unsupported requirements: %s", (query) => {
    expect(solve(query)).toBeUndefined();
  });
});
