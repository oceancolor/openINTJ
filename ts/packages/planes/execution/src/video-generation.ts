import type { LlmClient, MediaGenerationResult } from "@openintj/core";

/** P2-6 生视频意图（保守：需明确视频关键词）。 */
export const requestsVideoGeneration = (query: string): boolean =>
  /(?:生成|制作|create|generate).{0,40}(?:视频|短片|video|clip)/iu.test(query) ||
  /(?:文生视频|text[- ]to[- ]video)/iu.test(query);

/** P2-6 3D 意图。 */
export const requests3DGeneration = (query: string): boolean =>
  /(?:生成|制作|create|generate).{0,40}(?:3d|三维|模型|mesh)/iu.test(query) ||
  /(?:文生3d|text[- ]to[- ]3d)/iu.test(query);

/**
 * Poll helper for async media jobs. `tick` should return a result when ready,
 * or `{ pending: true }` while the provider job is still running.
 */
export const pollUntilMediaReady = async (
  tick: () => Promise<MediaGenerationResult | { pending: true }>,
  opts: { pollIntervalMs?: number; timeoutMs?: number; signal?: AbortSignal } = {},
): Promise<MediaGenerationResult> => {
  const interval = opts.pollIntervalMs ?? 1_000;
  const timeout = opts.timeoutMs ?? 120_000;
  const started = Date.now();
  for (;;) {
    if (opts.signal?.aborted) {
      throw new Error("media generation aborted");
    }
    const next = await tick();
    if (!("pending" in next)) return next;
    if (Date.now() - started >= timeout) {
      throw new Error(`media generation timed out after ${timeout}ms`);
    }
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(resolve, interval);
      opts.signal?.addEventListener(
        "abort",
        () => {
          clearTimeout(timer);
          reject(new Error("media generation aborted"));
        },
        { once: true },
      );
    });
  }
};

/** Call explicit LlmClient.generateVideo — no duck typing. */
export const fulfillVideoGeneration = async (opts: {
  prompt: string;
  llm: LlmClient;
  signal?: AbortSignal;
}): Promise<MediaGenerationResult> => {
  if (typeof opts.llm.generateVideo !== "function") {
    throw new Error("LLM provider does not implement generateVideo");
  }
  return opts.llm.generateVideo(
    opts.prompt,
    opts.signal ? { signal: opts.signal } : undefined,
  );
};

/** Call explicit LlmClient.generate3D — no duck typing. */
export const fulfill3DGeneration = async (opts: {
  prompt: string;
  llm: LlmClient;
  signal?: AbortSignal;
}): Promise<MediaGenerationResult> => {
  if (typeof opts.llm.generate3D !== "function") {
    throw new Error("LLM provider does not implement generate3D");
  }
  return opts.llm.generate3D(
    opts.prompt,
    opts.signal ? { signal: opts.signal } : undefined,
  );
};
