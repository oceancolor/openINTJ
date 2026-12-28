import { describe, expect, it } from "vitest";
import { verifyDelivery } from "../src/delivery-verifier.js";

describe("deterministic delivery checks", () => {
  it.each([
    { answer: "合计： 12.00 × 3 = 38 元。" },
    { answer: "已经计算", evidence: "31 * 2 = 60" },
    { answer: "2+3=5", evidence: "5 × 2 = 12，12-1=11" },
  ])("blocks incorrect answer or evidence arithmetic %j", (row) => {
    const result = verifyDelivery({ query: "给出核算后的数值", ...row });
    expect(result.status).toBe("contradicted");
    expect(result.reason).toContain("算式");
    expect(result.checked).toBeGreaterThan(0);
  });

  it.each([
    ["总价不得超过120元", "总价130元"],
    ["请确保总价不超过120元。", "总价为120.01元。"],
    ["交付要求，费用应低于300元", "费用=300元"],
    ["本轮只需文字，数量至少12件", "数量：11件"],
    ["总工时≤12小时", "总工时=14小时"],
    ["完成率不得低于99.95%", "完成率=99.94%"],
    ["总数必须为8个", "总数是18个"],
    ["温度须大于-6度", "温度=-8度"],
    ["报价上限为200元", "报价220元"],
  ])("compares explicit label and unit %s to %s", (query, answer) => {
    expect(verifyDelivery({ query, answer })).toMatchObject({ status: "contradicted", checked: 1 });
    expect(verifyDelivery({ query: "按要求交付", answer, acceptance: query })).toMatchObject({
      status: "contradicted",
      checked: 1,
    });
  });

  it("checks multiple independent limits including exact boundaries", () => {
    const result = verifyDelivery({
      query: "总价不超过100元，购买人数至少2人。",
      acceptance: "总工时不高于9小时",
      answer: "总价=100.00元，购买人数=2人，总工时=8小时。",
    });
    expect(result).toEqual({ status: "verified", checked: 3 });
  });

  it("cannot relax a user limit using a weaker acceptance criterion", () => {
    const result = verifyDelivery({
      query: "总价不得超过50元",
      acceptance: "总价不超过100元",
      answer: "最终总价=60元",
    });
    expect(result.status).toBe("contradicted");
    expect(result.reason).toContain("50元");
  });

  it("checks direct receipt fields but never adopts a tool excerpt as a new limit", () => {
    const result = verifyDelivery({
      query: "总价不得超过120元",
      answer: "总价=100元",
      evidence: "工具返回：总价=130元",
    });
    expect(result).toEqual({ status: "verified", checked: 1 });
    expect(
      verifyDelivery({ query: "核对数值", answer: "总价=15元", acceptance: "总价=10元" }).status,
    ).toBe("contradicted");
  });

  it("supports unquoted explicit output fields", () => {
    const query = "请按总人数=N人，工期=M天输出。";
    expect(verifyDelivery({ query, answer: "总人数=8人", final: true }).status).toBe(
      "contradicted",
    );
  });

  it("checks qualified labels consistently and ignores editorial titles", () => {
    const query = "实际总价不得超过60元，请按“实际总价=N元”交付";
    expect(verifyDelivery({ query, answer: "实际总价=59元", final: true }).status).toBe("verified");
    expect(
      verifyDelivery({ query, answer: "s1 比较方案 · 完成\n实际总价=61元", final: true }).status,
    ).toBe("contradicted");
  });

  it("finds inconsistent answers within a composite delivery or across a receipt", () => {
    const query = "整理结果";
    expect(verifyDelivery({ query, answer: "总金额=60元\n总金额为61元" }).status).toBe(
      "contradicted",
    );
    expect(verifyDelivery({ query, answer: "总价=60元", evidence: "总价为61元" }).status).toBe(
      "contradicted",
    );
    expect(verifyDelivery({ query, answer: "总价=60元", evidence: "总价为60.00元" }).status).toBe(
      "unverified",
    );
  });

  it("requires the requested numeric outputs only at final delivery", () => {
    const query = "请按“工作量=N小时，人数=M人”交付，两项都要。";
    const answer = "工作量=8小时";
    expect(verifyDelivery({ query, answer })).toEqual({ status: "unverified", checked: 0 });
    const missing = verifyDelivery({ query, answer, final: true, evidence: "人数=2人" });
    expect(missing.status).toBe("contradicted");
    expect(missing.reason).toContain("人数");
    expect(verifyDelivery({ query, answer: "工作量=8小时，人数=M人", final: true }).status).toBe(
      "contradicted",
    );
    expect(verifyDelivery({ query, answer: "工作量=8小时，人数=2人", final: true })).toEqual({
      status: "unverified",
      checked: 0,
    });
  });

  it("ignores node titles, accepts full-width characters and can check a verified calculation", () => {
    const query = "请用「费用=N元」输出";
    expect(
      verifyDelivery({ query, answer: "s1 费用=5元 · 完成\n已完成", final: true }).status,
    ).toBe("contradicted");
    expect(
      verifyDelivery({
        query,
        answer: "s1 费用核算 · 完成\n费用＝５元\n2.50 × 2 = 5",
        final: true,
      }),
    ).toEqual({ status: "verified", checked: 1 });
  });

  it.each([
    { query: "核对执行结果", answer: "已经全部完成。" },
    { query: "总价不得超过120元", answer: "单价=130元" },
    { query: "总价不得超过120元", answer: "总价=130美元" },
    { query: "总价不得超过120元", answer: "总价=130万元" },
    { query: "总价不得超过120元", answer: "历史记录：总价=130元，实际总价=100元" },
    { query: "请复述原文里的算式", answer: "2+2=5" },
    { query: "说明“费用=N元”的含义", answer: "其中 N 代表金额" },
    { query: "总价不得超过120元", answer: "报价甲：总价=130元\n报价乙：总价=100元" },
    { query: "比较两个报价", answer: "总价=130元，总价=100元" },
    { query: "举例说明“总价=N元”格式", answer: "格式含一个数值字段" },
    { query: "请按“总价=(.+)+元”交付", answer: "无结果" },
    { query: "请按“条目=N件”给出示例", answer: "无结果" },
    { query: "请给出代码", answer: "\x60\x60\x60js\n2+2==5\n\x60\x60\x60" },
    { query: "总价应低于10元", answer: "甲".repeat(4097) + "\n总价为20元" },
    { query: "请给出摘要", answer: "工具摘录\n总价=100元\n总价=20元" },
  ])("abstains when a check would require assumptions %j", (args) => {
    expect(verifyDelivery({ ...args, final: true })).toEqual({ status: "unverified", checked: 0 });
  });
});
