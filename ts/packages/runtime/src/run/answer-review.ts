import type { LlmClient, TaoResult } from "@openintj/core";
import { enforceProductBehaviorAnswer, resolveSearchEvidenceStatus } from "@openintj/shared";

/** A reviewed draft may not undo a cancellation, unblock a failed run, or
 * invoke actions. All three hosts persist and score the same reviewed result. */
export async function reviewFinalAnswer(
  result: TaoResult,
  query: string,
  llm: LlmClient,
  signal?: AbortSignal,
): Promise<void> {
  if (result.status !== "completed") return;
  signal?.throwIfAborted();
  const review = await enforceProductBehaviorAnswer({
    query,
    draft: result.finalAnswer,
    searchEvidence: resolveSearchEvidenceStatus(result.trajectory),
    revise: async (instruction) =>
      llm.chat(
        [
          { role: "system", content: "你是最终答案编辑器。严格完成用户要求，只输出修订后的答案。" },
          { role: "user", content: instruction },
        ],
        { temperature: 0, maxTokens: 768, ...(signal ? { signal } : {}) },
      ),
  });
  signal?.throwIfAborted();
  result.finalAnswer = review.answer;
  const { metrics } = result;
  if (review.judgment) {
    metrics.intjLocalJudgment = 1;
    if (review.judgment.verdict) metrics["intjVerdict_" + review.judgment.verdict] = 1;
    if (review.judgment.basis === "insufficient" || review.judgment.basis === "conflict")
      metrics.intjInsufficientEvidence = 1;
  }
  if (review.checked) metrics.intjCheckedClaims = review.checked;
  if (review.revised) metrics.intjAnswerRevised = 1;
  if (review.rejected) {
    result.status = "failed";
    result.failureReason = "verification_" + review.rejected;
    metrics.intjVerificationFailed = 1;
  }
}
