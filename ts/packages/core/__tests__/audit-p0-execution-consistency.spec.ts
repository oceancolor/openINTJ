/**
 * P3-1 audit FINDING 回流（P0-1 执行一致性）。
 * 历史 FINDING 7-1：需落盘却 0 次 write_file 仍以 ok/FINAL 交付「已写入」。
 * 现状：闸门禁止 ok；本文件保持 FINDING 标注可 grep，断言已转绿。
 */
import { describe, expect, it } from "vitest";
import {
  DEFAULT_REACT_CONFIG,
  HookBus,
  type HookLogger,
  type LlmClient,
  type ReactConfig,
  ReactStateMachine,
  type ToolCallResult,
  type ToolDescriptor,
} from "../src/index.js";

const silentLogger: HookLogger = { warn: () => {}, error: () => {} };

const makeLlm = (responses: string[]): LlmClient => {
  let i = 0;
  return {
    async chat() {
      const r = responses[i] ?? responses.at(-1) ?? "FINAL: done";
      i++;
      return r;
    },
    async visionChat() {
      return "FINAL: done";
    },
    getStatus() {
      return {
        provider: "test",
        model: "mock",
        available: true,
        mode: "live",
        status: "connected",
        visionSupported: false,
      };
    },
  };
};

const writeTools: ToolDescriptor[] = [
  {
    name: "write_file",
    description: "write",
    inputSchema: { path: "string", content: "string" },
    outputSchema: {},
    permissions: ["filesystem.write"],
    timeoutS: 30,
    idempotent: false,
    errorSemantics: "fail_fast",
  },
];

const baseConfig: ReactConfig = { ...DEFAULT_REACT_CONFIG, maxIterations: 3 };

describe("audit-p0-execution-consistency (P3-1)", () => {
  it("FINDING 7-1 → FIXED: claimed multi-file write without tools must not complete ok", async () => {
    // FINDING: 声称「已分别写入 a.md 和 b.md」且 toolCalls=0 → 实际曾 ok；现禁止。
    // 文件:行（修复点）: packages/core/src/loop/react.ts P0-1 gate
    const llm = makeLlm([
      "Thought: 已分别写入\nFINAL: 已分别写入 a.md 和 b.md",
      "Thought: 已分别写入\nFINAL: 已分别写入 a.md 和 b.md",
      "Thought: 已分别写入\nFINAL: 已分别写入 a.md 和 b.md",
    ]);
    const sm = new ReactStateMachine({
      config: baseConfig,
      hooks: new HookBus({ logger: silentLogger }),
      llm,
      toolRunner: async (): Promise<ToolCallResult> => ({
        toolName: "noop",
        success: false,
        error: "unused",
        durationMs: 0,
        traceId: "",
        callId: "x",
      }),
    });
    const out = await sm.run({
      messages: [{ role: "user", content: "请分别写入 a.md 和 b.md" }],
      availableTools: writeTools,
      taoIteration: 1,
      systemPrompt: "",
    });
    expect(out.status).not.toBe("ok");
    expect(out.finalAnswer).toContain("执行一致性");
  });
});
