/**
 * P3-1 audit FINDING 回流（P0-2 反馈信号）。
 * 历史 FINDING L2：cancelled/max_iterations/blocked 等一律 +0.2 弱正。
 * 现状：仅 completed=+1、failed/timeout=-0.5、其余 0。
 */
import { describe, expect, it } from "vitest";
import { outcomeSignal } from "../src/routing.js";

describe("audit-p0-outcome-signal (P3-1)", () => {
  it("FINDING L2 → FIXED: non-terminal statuses are neutral (0), not weak-positive", () => {
    // FINDING: 声称学习信号区分成败 → 实际 cancelled/blocked 也 +0.2
    // 文件: packages/classifier/src/routing.ts outcomeSignal
    expect(outcomeSignal("completed")).toBe(1);
    expect(outcomeSignal("failed")).toBe(-0.5);
    expect(outcomeSignal("timeout")).toBe(-0.5);
    for (const s of ["cancelled", "max_iterations", "blocked", "error", "unknown"]) {
      expect(outcomeSignal(s)).toBe(0);
    }
  });
});
