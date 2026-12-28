import { describe, expect, it } from "vitest";
import {
  compareNumericExpressions,
  evaluateNumericExpression,
  verifyArithmeticClaims,
} from "../src/numeric-verifier.js";

describe("bounded decimal expressions", () => {
  it.each([
    ["0.1 + 0.2", "0.3"],
    ["0.3 - 0.1 - 0.2", "0"],
    ["2.50 × 3 + .05", "7.55"],
    ["（１８．５０－３）÷ ２", "7.75"],
    ["1 + 2 * 3 - 4 / 2", "5"],
    ["(1 + 2) * (3 - 4 / 2)", "3"],
    ["-(-1.50)/(-2)", "-0.75"],
    ["4 × −3", "-12"],
    ["-000.000", "0"],
    ["120/5/3", "8"],
    ["(1/3 + 2/3) * 0.50", "0.5"],
    ["9007199254740993 + 1", "9007199254740994"],
  ])("evaluates %s exactly", (input, answer) => {
    expect(evaluateNumericExpression(input)).toBe(answer);
  });

  it.each([
    "",
    " ",
    "1 2",
    "1/3",
    "6 / (2 - 2)",
    "0/0",
    "null",
    "0x10",
    "2..3",
    ".",
    "2²",
    "2e4",
    "10%",
    "2(3)",
    "x=4",
    "(12+3",
    "3+2)",
    "( )",
    "1 +",
    "3**2",
    "1 + foo(3)",
    "3; process.exit()",
    "9".repeat(49),
    "1+".repeat(512) + "1",
    "(".repeat(17) + "1" + ")".repeat(17),
  ])("declines invalid or non-finite decimal %s", (input) => {
    expect(evaluateNumericExpression(input)).toBeUndefined();
  });

  it.each([
    ["0.1+0.2", "=", "0.3", true],
    ["12.99 * 4", "<=", "51.95", false],
    ["1/3", ">", "0.333333333333333333333333333", true],
    ["-1 / -3", "==", "2/6", true],
    ["1 / -3", "≥", "-0.33", false],
    ["-2", "≤", "-1", true],
    ["12", "＜", "12", false],
    ["31", "≠", "9 + 22", false],
    ["2", " != ", "1 + 2", true],
    ["1/0", ">", "5", undefined],
    ["1", "=", "0/0", undefined],
    ["-1", "===", "-1", undefined],
  ] as const)("compares %s %s %s", (a, op, b, expected) => {
    expect(compareNumericExpressions(a, op, b)).toBe(expected);
  });
});

describe("explicit arithmetic claims in short answers", () => {
  it("keeps exact money calculations and chains", () => {
    expect(
      verifyArithmeticClaims("合计： 0.10 元 + 0.2 元 = 0.30 元。另计，(1+2)×4=12≤13。"),
    ).toEqual({ status: "verified", checked: 3 });
    expect(verifyArithmeticClaims("反对。总价为 19.99 × 3 = 59.97 元。")).toEqual({
      status: "verified",
      checked: 1,
    });
    expect(verifyArithmeticClaims("1/3 = 2/6 < 3/6")).toEqual({ status: "verified", checked: 2 });
  });

  it("finds a wrong middle assertion even if the last one holds", () => {
    const check = verifyArithmeticClaims("8-3=5，5 × 2 = 12；12 ÷ 4 = 3。");
    expect(check).toMatchObject({ status: "contradicted", checked: 2 });
    expect(check.reason).toContain("左侧为10");
    expect(check.reason).toContain("右侧为12");
  });

  it("checks each link independently, including negative comparisons", () => {
    expect(verifyArithmeticClaims("−（３＋４）＝−７＞−５")).toMatchObject({
      status: "contradicted",
      checked: 2,
    });
    expect(verifyArithmeticClaims("2+3=5=9")).toMatchObject({
      status: "contradicted",
      checked: 2,
    });
    expect(verifyArithmeticClaims("2/3=0.6667")).toMatchObject({
      status: "contradicted",
      checked: 1,
    });
  });

  it.each([
    "总价 88 元",
    "共计=45元",
    "3 + 8",
    "x=2+2=9",
    "a2 + 5=8",
    "total2 + 5=8",
    "1元2元=12元",
    "3+5=8x",
    "2026-12-31=日期",
    "2025/03/02 = 2025/03/03",
    "编号 3-4=123",
    "1m=100cm",
    "1 元 = 100 分",
    "2千米×3=6000米",
    "1美元=7元",
    "2+3=50%",
    "1,000 + 2 = 1002",
    "1.2.3+4=5",
    "例子：3+4=5",
    "假如 3+5=7",
    "3+3=5 是错误的",
    "3+4=5？",
    "3+4=5?",
    "「3+5=4」",
    "if (1+1==3)",
    "const n = 1+1=3;",
    "\x60\x60\x60js\n3+2==8\n\x60\x60\x60",
    "0/0=0",
    "1/0>5",
    "2 + 3 = 5 +",
    "0".repeat(4200) + "=3",
  ])("abstains for an unsupported or ambiguous fragment %s", (text) => {
    expect(verifyArithmeticClaims(text)).toEqual({ status: "unverified", checked: 0 });
  });
});
