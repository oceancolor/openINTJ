import { describe, expect, it } from "vitest";
import { resolveSubagentLimits, resolveSubagentsEnabled } from "../src/subagent.js";

describe("P2-3 subagent defaults", () => {
  it("defaults enabled unless SUBAGENTS=0", () => {
    expect(resolveSubagentsEnabled(undefined, {})).toBe(true);
    expect(resolveSubagentsEnabled(undefined, { OPENINTJ_SUBAGENTS: "0" })).toBe(false);
    expect(resolveSubagentsEnabled(false, {})).toBe(false);
    expect(resolveSubagentsEnabled(true, { OPENINTJ_SUBAGENTS: "0" })).toBe(true);
  });

  it("defaults concurrent=5 depth=1", () => {
    expect(resolveSubagentLimits({})).toEqual({
      maxConcurrent: 5,
      maxDepth: 1,
      timeoutMs: 120_000,
    });
    expect(resolveSubagentLimits({ OPENINTJ_SUBAGENT_MAX_CONCURRENT: "3" }).maxConcurrent).toBe(3);
  });
});
