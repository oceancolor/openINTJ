import { describe, expect, it } from "vitest";
import {
  FIELD_REVIEW_THRESHOLD,
  evaluateFieldGate,
  isCandidateAutoApplicable,
  resolveAutoApplyPolicy,
} from "../src/activation-gate.js";

describe("P2-4 activation gate", () => {
  it("G-field fails below threshold", () => {
    const gate = evaluateFieldGate({ shadowOnly: 10, applied: 3, dismissed: 2, reviewed: 5 });
    expect(gate.passed).toBe(false);
    expect(gate.threshold).toBe(FIELD_REVIEW_THRESHOLD);
  });

  it("G-field passes at threshold", () => {
    const gate = evaluateFieldGate({
      shadowOnly: 0,
      applied: 30,
      dismissed: 20,
      reviewed: 50,
    });
    expect(gate.passed).toBe(true);
  });

  it("auto-apply stays off when env unset", () => {
    const policy = resolveAutoApplyPolicy({});
    expect(policy.enabled).toBe(false);
    const field = evaluateFieldGate({ shadowOnly: 0, applied: 50, dismissed: 0, reviewed: 50 });
    expect(isCandidateAutoApplicable({ section: "preferences" }, policy, field)).toBe(false);
  });

  it("auto-apply requires both env and G-field", () => {
    const policy = resolveAutoApplyPolicy({ OPENINTJ_MEMORY_AUTO_APPLY: "preferences" });
    const weak = evaluateFieldGate({ shadowOnly: 0, applied: 1, dismissed: 0, reviewed: 1 });
    expect(isCandidateAutoApplicable({ section: "preferences" }, policy, weak)).toBe(false);
    const strong = evaluateFieldGate({
      shadowOnly: 0,
      applied: 40,
      dismissed: 10,
      reviewed: 50,
    });
    expect(isCandidateAutoApplicable({ section: "preferences" }, policy, strong)).toBe(true);
    expect(isCandidateAutoApplicable({ section: "facts" }, policy, strong)).toBe(false);
  });
});
