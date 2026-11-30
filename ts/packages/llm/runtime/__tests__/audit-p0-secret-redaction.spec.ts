/**
 * P3-1 audit FINDING 回流（P0-4 密钥脱敏）。
 * 历史 FINDING：裸 sk- 脱敏后仍残留原文片段。
 * 现状：整段抹掉为 sk- [REDACTED]。
 */
import { describe, expect, it } from "vitest";
import { sanitizeModelRuntimeErrorMessage } from "../src/errors.js";

describe("audit-p0-secret-redaction (P3-1)", () => {
  it("FINDING bare-sk → FIXED: no residual secret material after redact", () => {
    // FINDING: 声称脱敏 → 实际 sk-xxxx [REDACTED] 仍泄漏密钥体
    // 文件: packages/llm/runtime/src/errors.ts sanitizeModelRuntimeErrorMessage
    const secret = "sk-abcdefghijklmnopqrstuvwxyz012345";
    const message = sanitizeModelRuntimeErrorMessage(`upstream 401 for ${secret}`);
    expect(message).toContain("sk- [REDACTED]");
    expect(message).not.toContain(secret);
    expect(message).not.toMatch(/sk-[A-Za-z0-9]{8,}/);
  });
});
