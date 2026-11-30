import { describe, expect, it } from "vitest";
import {
  FIELD_DEADLINE_MS,
  FIELD_REVIEW_THRESHOLD,
  evaluateFieldGate,
  isCandidateAutoApplicable,
  normalizeWhitelistToken,
  resolveAutoApplyPolicy,
} from "../src/activation-gate.js";

describe("P2-4 / P3-4 activation gate", () => {
  it("G-field fails below threshold and before deadline", () => {
    const gate = evaluateFieldGate(
      { shadowOnly: 10, applied: 3, dismissed: 2, reviewed: 5 },
      { nowMs: FIELD_DEADLINE_MS - 1 },
    );
    expect(gate.passed).toBe(false);
    expect(gate.threshold).toBe(FIELD_REVIEW_THRESHOLD);
  });

  it("G-field passes at threshold (count arm)", () => {
    const gate = evaluateFieldGate(
      {
        shadowOnly: 0,
        applied: 30,
        dismissed: 20,
        reviewed: 50,
      },
      { nowMs: FIELD_DEADLINE_MS - 1 },
    );
    expect(gate.passed).toBe(true);
    expect(gate.via).toBe("count");
  });

  it("G-field passes on deadline even with low reviews", () => {
    const gate = evaluateFieldGate(
      { shadowOnly: 0, applied: 0, dismissed: 0, reviewed: 0 },
      { nowMs: FIELD_DEADLINE_MS },
    );
    expect(gate.passed).toBe(true);
    expect(gate.via).toBe("deadline");
  });

  it("auto-apply stays off when env unset", () => {
    const policy = resolveAutoApplyPolicy({});
    expect(policy.enabled).toBe(false);
    const field = evaluateFieldGate({ shadowOnly: 0, applied: 50, dismissed: 0, reviewed: 50 });
    expect(isCandidateAutoApplicable({ kind: "preference" }, policy, field)).toBe(false);
  });

  it("auto-apply requires both env and G-field; whitelist uses kind aliases", () => {
    expect(normalizeWhitelistToken("preferences")).toBe("preference");
    expect(normalizeWhitelistToken("facts")).toBe("fact");
    const policy = resolveAutoApplyPolicy({ OPENINTJ_MEMORY_AUTO_APPLY: "preferences" });
    const weak = evaluateFieldGate(
      { shadowOnly: 0, applied: 1, dismissed: 0, reviewed: 1 },
      { nowMs: FIELD_DEADLINE_MS - 1 },
    );
    expect(isCandidateAutoApplicable({ kind: "preference" }, policy, weak)).toBe(false);
    const strong = evaluateFieldGate({
      shadowOnly: 0,
      applied: 40,
      dismissed: 10,
      reviewed: 50,
    });
    expect(isCandidateAutoApplicable({ kind: "preference" }, policy, strong)).toBe(true);
    expect(isCandidateAutoApplicable({ kind: "fact" }, policy, strong)).toBe(false);
  });
});
