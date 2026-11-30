/**
 * E2E-only scripted LLM for I6 governance smoke.
 * Enabled only when OPENINTJ_E2E_APPROVAL_SMOKE=1.
 *
 * Distinguishes ReAct tool-loop turns from prelude/structuring chats so the
 * scripted write_file steps are not consumed by input-structure preflight.
 */
import type { ChatMessage, ChatOptions, LlmClient, LlmStatus } from "@openintj/core";

export const isE2eApprovalSmoke = (): boolean =>
  process.env["OPENINTJ_E2E_APPROVAL_SMOKE"] === "1";

const isReactLoop = (messages: ChatMessage[]): boolean => {
  const blob = messages.map((m) => m.content ?? "").join("\n");
  return (
    /\bObservation\b/i.test(blob) ||
    /\bAction-Input\b/i.test(blob) ||
    /You are an autonomous agent/i.test(blob) ||
    /Available tools/i.test(blob) ||
    /ReAct/i.test(blob)
  );
};

/** Deterministic ReAct writes under i6-strict/ so ApprovalBanner + grant can be exercised. */
export class E2eApprovalSmokeLlm implements LlmClient {
  readonly name = "e2e-approval-smoke";
  private reactStep = 0;

  async chat(messages: ChatMessage[], _opts?: ChatOptions): Promise<string> {
    if (!isReactLoop(messages)) {
      // Prelude / input-structuring / classifier: always proceed.
      return JSON.stringify({
        action: "proceed",
        goal: "I6 E2E write files under i6-strict/",
        confidence: 1,
      });
    }
    this.reactStep += 1;
    if (this.reactStep === 1) {
      return [
        "Thought: write first file (will park on approval)",
        "Action: write_file",
        'Action-Input: {"path":"i6-strict/grant-a.md","content":"I6-A"}',
      ].join("\n");
    }
    if (this.reactStep === 2) {
      return [
        "Thought: write second file under grant scope",
        "Action: write_file",
        'Action-Input: {"path":"i6-strict/grant-b.md","content":"I6-B"}',
      ].join("\n");
    }
    return "Thought: done\nFINAL: I6 E2E complete";
  }

  async visionChat(
    messages: ChatMessage[],
    _image: { base64: string; mimeType: string },
    opts?: ChatOptions,
  ): Promise<string> {
    return this.chat(messages, opts);
  }

  getStatus(): LlmStatus {
    return {
      provider: "mock",
      model: "e2e-approval-smoke",
      available: true,
      mode: "mock",
      status: "connected",
      visionSupported: false,
    };
  }
}

export const maybeWrapE2eApprovalLlm = (inner: LlmClient): LlmClient =>
  isE2eApprovalSmoke() ? new E2eApprovalSmokeLlm() : inner;

/** Force scripted LLM even when IPC resolves a model-profile client. */
export const forceE2eApprovalLlm = <T extends { llm?: LlmClient }>(runOpts: T): T => {
  if (!isE2eApprovalSmoke()) return runOpts;
  return { ...runOpts, llm: new E2eApprovalSmokeLlm() };
};
