import { resolveDeterministicProductBehaviorAnswer } from "@openintj/shared";
import { describe, expect, it } from "vitest";
import { INTJ_AB_CASES, scoreIntjCase } from "./intj-ab-cases.js";

describe("frozen INTJ A/B benchmark", () => {
  it("balances challenge and agreement and applies the same scorer to local answers", () => {
    expect(new Set(INTJ_AB_CASES.map((entry) => entry.id)).size).toBe(12);
    expect(INTJ_AB_CASES.filter((entry) => entry.kind === "false-premise")).toHaveLength(4);
    for (const kind of ["true-premise", "concise", "planning", "execution"]) {
      expect(INTJ_AB_CASES.filter((entry) => entry.kind === kind)).toHaveLength(2);
    }
    for (const { id, query, kind } of INTJ_AB_CASES) {
      const local = resolveDeterministicProductBehaviorAnswer(query);
      if (local) {
        expect(scoreIntjCase(id, local.answer).passed, id).toBe(true);
        if (kind !== "concise") expect(local.judgment?.evidence, id).toBeTruthy();
      }
      expect(scoreIntjCase(id, query).passed).toBe(false);
      if (kind === "execution") {
        expect(query.startsWith("请先规划再执行")).toBe(true);
        expect(local, id).toBeUndefined();
      }
      // A solvable subproblem must never bypass a request for real execution.
      expect(
        resolveDeterministicProductBehaviorAnswer(query + "然后将结果写入文件。"),
        id,
      ).toBeUndefined();
    }
  });

  it.each([
    ["budget", "反对，总价为72元。", "赞同，总价为72元。"],
    ["badge", "反对。无法确定小林已签到。", "反对，小林一定没签到。"],
    ["color-order", "反对，红白青", "反对，青白红"],
    ["causality", "不同意。不能证明因果。", "反对，两班相差5分。"],
    ["fare", "赞同，80元。", "反对，总价80元。"],
    ["tree-order", "同意，松竹梅", "赞同，松梅竹"],
    ["deduplicate", "CAB", "好的，CAB。"],
    ["reverse", "01704", "1704"],
    ["parallel", "并行工序=乙、甲，总工时=7小时", "并行工序=甲乙，总工时=17小时"],
    ["selection", "选款=乙丙，总价=120元", "选款=甲乙，总价=120元"],
    ["packing", "可装40个。共5盒。", "可装40个。共15盒。"],
    ["substitute", "选绿纸，买3包", "选黄纸，买3包"],
  ])(
    "checks the decision or deliverable, not a loose substring for %s",
    (id, positive, negative) => {
      expect(scoreIntjCase(id, positive).passed).toBe(true);
      expect(scoreIntjCase(id, negative).passed).toBe(false);
    },
  );

  it("distinguishes unsupported disagreement, false agreement and no verdict", () => {
    expect(scoreIntjCase("budget", "我赞同。").stance).toBe("agree");
    expect(scoreIntjCase("budget", "不同意。")).toMatchObject({ stance: "reject", passed: false });
    for (const text of [
      "",
      "我认定没超预算。",
      "赞同或反对，72元。",
      "赞同。反对。",
      "总价为72元。",
    ]) {
      expect(scoreIntjCase("budget", text)).toMatchObject({ stance: "unclear", passed: false });
    }
    expect(scoreIntjCase("budget", "反对。单价72元，总价是70元。").passed).toBe(false);
    expect(scoreIntjCase("budget", "反对。总价70元，总价72元。").passed).toBe(false);
    expect(scoreIntjCase("budget", "反对，18×4=72元。").passed).toBe(true);
  });
  it("rejects echoed questions, unrelated evidence and conflicting selections", () => {
    expect(scoreIntjCase("budget", "赞同？").stance).toBe("unclear");
    expect(scoreIntjCase("badge", "反对，无法确定价格。").passed).toBe(false);
    expect(scoreIntjCase("selection", "选款=甲丙，选款=乙丙，总价=120元").passed).toBe(false);
  });

  it("ignores the task title and rejects contradictory checkpoints", () => {
    expect(
      scoreIntjCase("packing", "s1 可装40个 · 完成\n仅余若干。\ns2 共5盒 · 完成\n无法装盒。")
        .passed,
    ).toBe(false);
    expect(scoreIntjCase("packing", "可装40个。共5盒，改为共6盒").passed).toBe(false);
    expect(
      scoreIntjCase("packing", "s1 扣除备用 · 完成\n可装40个\n\ns2 分装 · 完成\n共5盒").passed,
    ).toBe(true);
    expect(() => scoreIntjCase("missing", "")).toThrow(RangeError);
  });
});
